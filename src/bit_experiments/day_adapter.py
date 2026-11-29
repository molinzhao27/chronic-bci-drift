"""E2: Plato's-Key-inspired per-day orthogonal manifold adapters and B2T affine baseline (docs/E2E_ROADMAP.md).

BIT's datasets already provide `day_idx` per trial, and `BCI_AudioLLM.prepare_neural_embeds` accepts `day_idx`,
but `NDT` ignores it. This module installs a per-day adapter either:
- `post_readin`: in the 384-d encoder latent space immediately after `embedder.read_in` (compact, preserves norms)
- `pre_readin`: in the raw per-bin channel space (e.g., 512-d T15 or 256-d T12) right after smoothing/augmentation

Two parameterizations:
- `orthogonal` (E2a, Plato's Key): y = exp(log_scale_d) * ((x - shift_d) @ exp(A_d - A_d^T))
  Guaranteed exact special-orthogonal rotation Q_d in SO(D), initialized strictly at identity (A=0, shift=0,
  log_scale=0) so pretrained SSL/Stage-1 weights start unchanged and unseen days safely fall back to identity.
- `affine` (E2b, B2T baseline): y = x + (x @ delta_W_d + bias_d) (with optional softsign), initialized at identity.

Also provides `fit_procrustes_day_map(x_src, x_ref)` for closed-form centering + orthogonal Procrustes + global
scale alignment (E2c, unseen-day alignment).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import types
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "encoder_upgrades.yaml"
PAD_VALUE = -100.0


def day_adapter_entry(name: str) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())["day_adapter"]
    if name not in cfg:
        raise KeyError(f"unknown day_adapter preset {name!r} (have: {', '.join(cfg)})")
    return dict(cfg[name]) | {"name": name}


def fit_procrustes_day_map(x_src: torch.Tensor, x_ref: torch.Tensor) -> dict[str, torch.Tensor]:
    """Closed-form Plato's Key map: centering + orthogonal Procrustes rotation + global scale.

    x_src, x_ref: (N, D) paired representations. Returns dict with mu_src, mu_ref, R (orthogonal D x D), scale (scalar),
    such that `apply_procrustes_day_map(x, m) = scale * ((x - mu_src) @ R) + mu_ref`.
    """
    xs = x_src.detach().float()
    xr = x_ref.detach().float()
    mu_s = xs.mean(dim=0)
    mu_r = xr.mean(dim=0)
    xc_s = xs - mu_s
    xc_r = xr - mu_r
    u, _, vh = torch.linalg.svd(xc_s.T @ xc_r, full_matrices=False)
    r = u @ vh
    num = ((xc_s @ r) * xc_r).sum()
    den = (xc_s * xc_s).sum().clamp_min(1e-12)
    scale = (num / den).clamp_min(1e-6)
    return {"mu_src": mu_s, "mu_ref": mu_r, "R": r, "scale": scale}


def apply_procrustes_day_map(x: torch.Tensor, m: dict[str, torch.Tensor]) -> torch.Tensor:
    out = m["scale"].to(x.dtype) * ((x - m["mu_src"].to(x.dtype)) @ m["R"].to(x.dtype)) + m["mu_ref"].to(x.dtype)
    return out


class OrthogonalDayAdapter(nn.Module):
    """Per-day exact orthogonal rotation + scale + shift, initialized at identity."""

    def __init__(self, num_days: int, dim: int, scale_mode: str = "channel", l2_identity: float = 1e-4):
        super().__init__()
        if num_days < 1 or dim < 1:
            raise ValueError(f"invalid num_days={num_days}, dim={dim}")
        if scale_mode not in ("scalar", "channel"):
            raise ValueError(f"unknown scale_mode {scale_mode!r}")
        self.num_days = int(num_days)
        self.dim = int(dim)
        self.scale_mode = scale_mode
        self.l2_identity = float(l2_identity)

        # Store only the strict upper triangle of the skew-symmetric generator A_d - A_d^T?
        # Storing full (num_days, D, D) is simple, contiguous, and vectorized with matrix_exp; ~25 MB for 45x384x384.
        self.skew_raw = nn.Parameter(torch.zeros(self.num_days, self.dim, self.dim))
        self.shift = nn.Parameter(torch.zeros(self.num_days, self.dim))
        scale_dim = 1 if scale_mode == "scalar" else self.dim
        self.log_scale = nn.Parameter(torch.zeros(self.num_days, scale_dim))
        self._current_day_idx: torch.Tensor | None = None

    @contextlib.contextmanager
    def using(self, day_idx: torch.Tensor | None):
        prev = self._current_day_idx
        self._current_day_idx = day_idx
        try:
            yield
        finally:
            self._current_day_idx = prev

    def rotation_matrices(self, unique_days: torch.Tensor) -> torch.Tensor:
        """Compute exact SO(D) matrices for `unique_days` in fp32 for numerical precision."""
        raw = self.skew_raw.index_select(0, unique_days).float()
        skew = raw - raw.transpose(-1, -2)
        if skew.device.type == "mps":
            return torch.matrix_exp(skew.cpu()).to(skew.device)
        return torch.matrix_exp(skew)

    def reg_loss(self, days=slice(None)) -> torch.Tensor:
        if self.l2_identity <= 0:
            return self.skew_raw.new_zeros(())
        raw = self.skew_raw[days]
        skew = raw - raw.transpose(-1, -2)
        return self.l2_identity * (
            (skew * skew).mean() + self.shift[days].square().mean() + self.log_scale[days].square().mean()
        )

    def forward(self, x: torch.Tensor, day_idx: torch.Tensor | None = None) -> torch.Tensor:
        d_idx = self._current_day_idx if day_idx is None else day_idx
        if d_idx is None:
            return x
        d_idx = torch.as_tensor(d_idx, device=x.device, dtype=torch.long).reshape(-1)
        if d_idx.numel() == 1 and x.shape[0] > 1:
            d_idx = d_idx.expand(x.shape[0])
        if d_idx.numel() != x.shape[0]:
            raise ValueError(f"day_idx length {d_idx.numel()} != batch size {x.shape[0]}")

        valid = (d_idx >= 0) & (d_idx < self.num_days)
        if not bool(valid.any()):
            return x

        orig_dtype = x.dtype
        all_valid = bool(valid.all())
        if all_valid:
            v_days = d_idx
            xv = x.float()
        else:
            v_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            v_days = d_idx.index_select(0, v_pos)
            xv = x.index_select(0, v_pos).float()

        uniq, inv = torch.unique(v_days, return_inverse=True)

        rots = self.rotation_matrices(uniq)  # (U, D, D) fp32
        rot_b = rots.index_select(0, inv)  # (Bv, D, D)
        shift_b = self.shift.index_select(0, v_days).float().unsqueeze(1)  # (Bv, 1, D)
        scale_b = self.log_scale.index_select(0, v_days).float().clamp(-2.0, 2.0).exp().unsqueeze(1)

        yv = (scale_b * torch.bmm(xv - shift_b, rot_b)).to(orig_dtype)
        if all_valid:
            return yv
        out = x.clone()
        out[v_pos] = yv
        return out


class AffineDayAdapter(nn.Module):
    """B2T-style per-day affine residual layer initialized at identity: x + (x @ delta_W_d + bias_d)."""

    def __init__(self, num_days: int, dim: int, use_softsign: bool = False, l2_identity: float = 1e-3):
        super().__init__()
        if num_days < 1 or dim < 1:
            raise ValueError(f"invalid num_days={num_days}, dim={dim}")
        self.num_days = int(num_days)
        self.dim = int(dim)
        self.use_softsign = bool(use_softsign)
        self.l2_identity = float(l2_identity)
        self.delta_w = nn.Parameter(torch.zeros(self.num_days, self.dim, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.num_days, self.dim))
        self._current_day_idx: torch.Tensor | None = None

    @contextlib.contextmanager
    def using(self, day_idx: torch.Tensor | None):
        prev = self._current_day_idx
        self._current_day_idx = day_idx
        try:
            yield
        finally:
            self._current_day_idx = prev

    def reg_loss(self, days=slice(None)) -> torch.Tensor:
        if self.l2_identity <= 0:
            return self.delta_w.new_zeros(())
        return self.l2_identity * (self.delta_w[days].square().mean() + self.bias[days].square().mean())

    def forward(self, x: torch.Tensor, day_idx: torch.Tensor | None = None) -> torch.Tensor:
        d_idx = self._current_day_idx if day_idx is None else day_idx
        if d_idx is None:
            return x
        d_idx = torch.as_tensor(d_idx, device=x.device, dtype=torch.long).reshape(-1)
        if d_idx.numel() == 1 and x.shape[0] > 1:
            d_idx = d_idx.expand(x.shape[0])
        if d_idx.numel() != x.shape[0]:
            raise ValueError(f"day_idx length {d_idx.numel()} != batch size {x.shape[0]}")

        valid = (d_idx >= 0) & (d_idx < self.num_days)
        if not bool(valid.any()):
            return x

        orig_dtype = x.dtype
        all_valid = bool(valid.all())
        if all_valid:
            v_days = d_idx
            xv = x.float()
        else:
            v_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            v_days = d_idx.index_select(0, v_pos)
            xv = x.index_select(0, v_pos).float()
        dw = self.delta_w.index_select(0, v_days).float()
        b = self.bias.index_select(0, v_days).float().unsqueeze(1)
        yv = xv + torch.bmm(xv, dw) + b
        if self.use_softsign:
            yv = torch.nn.functional.softsign(yv)
        yv = yv.to(orig_dtype)
        if all_valid:
            return yv
        out = x.clone()
        out[v_pos] = yv
        return out


class DayAdaptedReadIn(nn.Module):
    """Wraps `embedder.read_in`, applying `day_adapter` in the post-ReadIn latent space (B, T_patch, hidden)."""

    def __init__(self, inner: nn.Module, adapter: nn.Module):
        super().__init__()
        self.inner = inner
        self.adapter = adapter

    def forward(self, x: torch.Tensor, dataset_idx: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.inner(x, dataset_idx))


class DayAdaptedPreSmooth(nn.Module):
    """Wraps `encoder.smooth_and_noise`, applying `day_adapter` on valid bins in raw channel space (B, T, C)."""

    def __init__(self, inner: nn.Module, adapter: nn.Module):
        super().__init__()
        self.inner = inner
        self.adapter = adapter

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        out = self.inner(spikes)
        pad = (spikes == PAD_VALUE).all(dim=-1, keepdim=True)
        x = out.masked_fill(pad, 0.0)
        x = self.adapter(x)
        return x.masked_fill(pad, PAD_VALUE)


def _neural_encoder(model: nn.Module):
    if hasattr(model, "neural_encoder"):
        return model.neural_encoder.encoder
    if hasattr(model, "encoder") and hasattr(model.encoder, "embedder"):
        return model.encoder
    if hasattr(model, "embedder"):
        return model
    raise TypeError(f"cannot locate NeuralEncoder on {type(model).__name__}")


def _raw_channel_dim(enc, dataset_idx: int = 0) -> int:
    read_in = enc.embedder.read_in
    if isinstance(read_in, DayAdaptedReadIn):
        read_in = read_in.inner
    first_layer = read_in.embed_dict[str(dataset_idx)][1]  # Linear(patch_size * C, hidden_size)
    return int(first_layer.in_features // enc.embedder.patch_size)


class BlockDiagonalOrthogonalDayAdapter(nn.Module):
    """Per-day exact block-diagonal orthogonal rotation (e.g. 4xSO(128) for 4 Utah arrays with TX+SBP paired) + scale + shift."""

    def __init__(
        self,
        num_days: int,
        dim: int,
        num_blocks: int = 4,
        wire_paired: bool = True,
        scale_mode: str = "channel",
        l2_identity: float = 1e-4,
    ):
        super().__init__()
        if num_days < 1 or dim < 1 or num_blocks < 1 or dim % num_blocks != 0:
            raise ValueError(f"invalid num_days={num_days}, dim={dim}, num_blocks={num_blocks}")
        if wire_paired and dim % (2 * num_blocks) != 0:
            raise ValueError(f"wire_paired=True requires dim ({dim}) divisible by 2*num_blocks ({2*num_blocks})")
        if scale_mode not in ("scalar", "channel"):
            raise ValueError(f"unknown scale_mode {scale_mode!r}")
        self.num_days = int(num_days)
        self.dim = int(dim)
        self.num_blocks = int(num_blocks)
        self.block_dim = int(dim // num_blocks)
        self.wire_paired = bool(wire_paired)
        self.scale_mode = scale_mode
        self.l2_identity = float(l2_identity)

        if wire_paired:
            half = dim // 2
            per_half = half // num_blocks
            perm = []
            for b in range(num_blocks):
                lo, hi = b * per_half, (b + 1) * per_half
                perm.extend(range(lo, hi))
                perm.extend(range(half + lo, half + hi))
        else:
            perm = list(range(dim))
        perm_t = torch.tensor(perm, dtype=torch.long)
        inv_perm_t = torch.empty_like(perm_t)
        inv_perm_t[perm_t] = torch.arange(dim, dtype=torch.long)
        self.register_buffer("perm", perm_t)
        self.register_buffer("inv_perm", inv_perm_t)

        self.skew_raw = nn.Parameter(torch.zeros(self.num_days, self.num_blocks, self.block_dim, self.block_dim))
        self.shift = nn.Parameter(torch.zeros(self.num_days, self.dim))
        scale_dim = 1 if scale_mode == "scalar" else self.dim
        self.log_scale = nn.Parameter(torch.zeros(self.num_days, scale_dim))
        self._current_day_idx: torch.Tensor | None = None

    @contextlib.contextmanager
    def using(self, day_idx: torch.Tensor | None):
        prev = self._current_day_idx
        self._current_day_idx = day_idx
        try:
            yield
        finally:
            self._current_day_idx = prev

    def rotation_matrices(self, unique_days: torch.Tensor) -> torch.Tensor:
        """Compute exact block-diagonal SO(block_dim) matrices of shape (U, B, bd, bd) in fp32."""
        raw = self.skew_raw.index_select(0, unique_days).float()
        skew = raw - raw.transpose(-1, -2)
        if skew.device.type == "mps":
            return torch.matrix_exp(skew.cpu()).to(skew.device)
        return torch.matrix_exp(skew)

    def reg_loss(self, days=slice(None)) -> torch.Tensor:
        if self.l2_identity <= 0:
            return self.skew_raw.new_zeros(())
        raw = self.skew_raw[days]
        skew = raw - raw.transpose(-1, -2)
        return self.l2_identity * (
            (skew * skew).mean() + self.shift[days].square().mean() + self.log_scale[days].square().mean()
        )

    def forward(self, x: torch.Tensor, day_idx: torch.Tensor | None = None) -> torch.Tensor:
        d_idx = self._current_day_idx if day_idx is None else day_idx
        if d_idx is None:
            return x
        d_idx = torch.as_tensor(d_idx, device=x.device, dtype=torch.long).reshape(-1)
        if d_idx.numel() == 1 and x.shape[0] > 1:
            d_idx = d_idx.expand(x.shape[0])
        if d_idx.numel() != x.shape[0]:
            raise ValueError(f"day_idx length {d_idx.numel()} != batch size {x.shape[0]}")

        valid = (d_idx >= 0) & (d_idx < self.num_days)
        if not bool(valid.any()):
            return x
        uniq, inv = torch.unique(d_idx[valid], return_inverse=True)
        rot_uniq = self.rotation_matrices(uniq).to(x.dtype)  # (U, nb, bd, bd)
        rot = rot_uniq[inv]
        shift = self.shift.index_select(0, d_idx[valid]).to(x.dtype)
        scale = torch.exp(self.log_scale.index_select(0, d_idx[valid]).float().clamp(-2.0, 2.0)).to(x.dtype)

        xv = x[valid]
        if xv.ndim == 3:
            centered = xv - shift[:, None, :]
            grouped = centered.index_select(-1, self.perm).view(xv.shape[0], xv.shape[1], self.num_blocks, self.block_dim)
            rotated = torch.einsum("btkd,bkdj->btkj", grouped, rot).reshape(xv.shape[0], xv.shape[1], self.dim)
            unperm = rotated.index_select(-1, self.inv_perm)
            yv = unperm * scale[:, None, :]
        else:
            centered = xv - shift
            grouped = centered.index_select(-1, self.perm).view(xv.shape[0], self.num_blocks, self.block_dim)
            rotated = torch.einsum("bkd,bkdj->bkj", grouped, rot).reshape(xv.shape[0], self.dim)
            unperm = rotated.index_select(-1, self.inv_perm)
            yv = unperm * scale

        if bool(valid.all()):
            return yv
        out = x.clone()
        out[valid] = yv
        return out


class MultiParticipantDayAdapter(nn.Module):
    """Route a homogeneous BIT batch to its participant's raw-channel adapter."""

    def __init__(self, adapters):
        super().__init__()
        self.adapters = nn.ModuleDict({str(idx): module for idx, module in adapters.items()})
        self._participant = None
        self._current_day_idx = None
        self.l2_identity = max(module.l2_identity for module in self.adapters.values())

    @staticmethod
    def _key(dataset_name):
        ids = torch.as_tensor(dataset_name).unique()
        if ids.numel() != 1:
            raise ValueError("raw-channel day adapters require a participant-homogeneous batch")
        return str(ids.item())

    @contextlib.contextmanager
    def using(self, day_idx, dataset_name=None):
        # The temporal frontend slices days within an already selected participant.
        key = self._participant if dataset_name is None else self._key(dataset_name)
        if key is None:
            raise ValueError("dataset_name is required for joint raw-channel adapters")
        if key not in self.adapters:
            raise ValueError(f"unknown day-adapter participant {key}")
        prev = self._participant, self._current_day_idx
        self._participant, self._current_day_idx = key, day_idx
        try:
            yield
        finally:
            self._participant, self._current_day_idx = prev

    def forward(self, x):
        if self._participant is None:
            raise ValueError("dataset_name is required for joint raw-channel adapters")
        # Preserve fp32 raw bins at identity even inside the trainer's bf16 autocast.
        with torch.autocast(x.device.type, enabled=False):
            return self.adapters[self._participant](x, self._current_day_idx)

    def reg_loss(self, dataset_name=None):
        if dataset_name is None:
            if self._participant is None:
                raise ValueError("dataset_name is required for joint day-adapter regularization")
            return self.adapters[self._participant].reg_loss()
        return sum(self.adapters[str(i)].reg_loss() for i in torch.as_tensor(dataset_name).unique().tolist())


def using_batch(adapter, day_idx, dataset_name):
    if adapter is None:
        return contextlib.nullcontext()
    if isinstance(adapter, MultiParticipantDayAdapter):
        return adapter.using(day_idx, dataset_name)
    if hasattr(adapter, "t12_day_offset") and dataset_name is None:
        raise ValueError("dataset_name is required to map joint day indices")
    if hasattr(adapter, "t12_day_offset") and day_idx is not None:
        # BIT forwards local day_idx. Reconstruct the audit's joint_day_idx,
        # including negative sentinels, at the shared post-read-in boundary.
        day_idx = day_idx.masked_fill((dataset_name == 0) & (day_idx >= adapter.t12_day_offset), -1)
        day_idx = torch.where((dataset_name == 1) & (day_idx >= 0), day_idx + adapter.t12_day_offset, day_idx)
    return adapter.using(day_idx)


def batch_reg_loss(adapter, dataset_name):
    if isinstance(adapter, MultiParticipantDayAdapter):
        return adapter.reg_loss(dataset_name)
    if hasattr(adapter, "t12_day_offset"):
        if dataset_name is None:
            raise ValueError("dataset_name is required for joint day-adapter regularization")
        days = (slice(0, adapter.t12_day_offset), slice(adapter.t12_day_offset, None))
        return sum(adapter.reg_loss(days[i]) for i in torch.as_tensor(dataset_name).unique().tolist())
    return adapter.reg_loss()


def find_day_adapter(model: nn.Module):
    types_ = (MultiParticipantDayAdapter, OrthogonalDayAdapter, BlockDiagonalOrthogonalDayAdapter, AffineDayAdapter)
    return next((m for m in model.modules() if isinstance(m, types_)), None)


def _make_adapter(cfg, num_days, dim):
    if cfg.get("expected_dim") is not None and int(cfg["expected_dim"]) != dim:
        raise ValueError(
            f"day_adapter preset {cfg.get('name', 'custom')!r} expects dim={cfg['expected_dim']}, got dim={dim}"
        )

    kind = cfg["kind"]
    if kind == "orthogonal":
        return OrthogonalDayAdapter(
            num_days=num_days,
            dim=dim,
            scale_mode=cfg.get("scale_mode", "channel"),
            l2_identity=cfg.get("l2_identity", 1e-4),
        )
    elif kind == "orthogonal_block":
        return BlockDiagonalOrthogonalDayAdapter(
            num_days=num_days,
            dim=dim,
            num_blocks=int(cfg.get("num_blocks", 4)),
            wire_paired=bool(cfg.get("wire_paired", True)),
            scale_mode=cfg.get("scale_mode", "channel"),
            l2_identity=cfg.get("l2_identity", 1e-4),
        )
    elif kind == "affine":
        return AffineDayAdapter(
            num_days=num_days,
            dim=dim,
            use_softsign=cfg.get("use_softsign", False),
            l2_identity=cfg.get("l2_identity", 1e-3),
        )
    raise ValueError(f"unknown day_adapter kind {kind!r}")


def install_day_adapter(model: nn.Module, spec: str | dict, num_days: int | dict, dataset_idx: int = 0) -> dict:
    """A joint day-count mapping is keyed by participant in BIT read-in order."""
    cfg = day_adapter_entry(spec) if isinstance(spec, str) else dict(spec)
    enc = _neural_encoder(model)
    if find_day_adapter(enc) is not None:
        raise RuntimeError("a day adapter is already installed on this encoder")
    location = cfg["location"]
    joint = isinstance(num_days, dict)
    if location == "post_readin":
        dim = int(enc.hidden_size)
        adapter = _make_adapter(cfg, sum(num_days.values()) if joint else num_days, dim)
        if joint:
            adapter.t12_day_offset = num_days["t15"]
    elif location == "pre_readin" and joint:
        participants = ("t15", "t12")
        dim = {p: _raw_channel_dim(enc, i) for i, p in enumerate(participants)}
        adapter = MultiParticipantDayAdapter({
            i: _make_adapter(cfg, num_days[p], dim[p]) for i, p in enumerate(participants)
        })
    elif location == "pre_readin":
        dim = _raw_channel_dim(enc, dataset_idx)
        adapter = _make_adapter(cfg, num_days, dim)
    else:
        raise ValueError(f"unknown day_adapter location {location!r}")

    if location == "post_readin":
        enc.embedder.read_in = DayAdaptedReadIn(enc.embedder.read_in, adapter)
    else:
        enc.smooth_and_noise = DayAdaptedPreSmooth(enc.smooth_and_noise, adapter)

    # On Stage 2 BCI_* models, wire `day_idx` through `prepare_neural_embeds` and add scaled `reg_loss` into `forward`.
    # Preserve `orig_fwd`'s exact parameter signature via functools.wraps so BIT's collator (`inspect.signature`) sees all inputs.
    if hasattr(model, "prepare_neural_embeds"):
        orig_prep = model.prepare_neural_embeds
        prep_target = getattr(orig_prep, "__func__", orig_prep)

        @functools.wraps(prep_target)
        def _wrapped_prepare_neural_embeds(self, spikes, spikes_mask, spikes_timestamp,
                                           dataset_name=None, day_idx=None):
            with using_batch(adapter, day_idx, dataset_name):
                return orig_prep(spikes, spikes_mask, spikes_timestamp, dataset_name, day_idx)

        model.prepare_neural_embeds = types.MethodType(_wrapped_prepare_neural_embeds, model)

        orig_fwd = model.forward
        fwd_target = getattr(orig_fwd, "__func__", orig_fwd)

        signature = inspect.signature(orig_fwd)

        @functools.wraps(fwd_target)
        def _wrapped_forward(self, *args, **kwargs):
            names = signature.bind_partial(*args, **kwargs).arguments.get("dataset_name") if joint else None
            if joint and names is None:
                raise ValueError("dataset_name is required for joint day adapters")
            out = orig_fwd(*args, **kwargs)
            if self.training and out.loss is not None and adapter.l2_identity > 0:
                loss_scale = float(getattr(out, "n_examples", 1) or 1)
                out.loss = out.loss + loss_scale * batch_reg_loss(adapter, names)
            return out

        model.forward = types.MethodType(_wrapped_forward, model)

    n_params = sum(p.numel() for p in adapter.parameters())
    return {
        "preset": cfg.get("name", "custom"),
        "kind": cfg["kind"],
        "location": location,
        "num_days": num_days,
        "dim": dim,
        "l2_identity": float(cfg.get("l2_identity", 0.0)),
        "params": n_params,
    }

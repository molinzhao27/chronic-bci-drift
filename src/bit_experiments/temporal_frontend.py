"""E5a residual convolutions for BIT's NDT. The original ReadIn owns the patch stride.

Training preserves BIT's batched forward at initialization. Evaluation uses the native-length
single-trial forward as its reference because BIT's bf16 attention can round differently on
a padded batch. Ragged evaluation also computes the batched values for discarded pad tokens.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from bit_experiments.day_adapter import _neural_encoder, _raw_channel_dim, find_day_adapter
from bit_experiments.stage2 import PAD_VALUE, PadMaskedSmoothing

REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "encoder_upgrades.yaml"
CHECKPOINT = "temporal_frontend.bin"


def _zero_output(in_dim: int, out_dim: int) -> nn.Linear:
    proj = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(proj.weight)
    nn.init.zeros_(proj.bias)
    return proj


class ConformerConv(nn.Module):
    def __init__(self, dim: int, kernel: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pointwise = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.group_norm = nn.GroupNorm(1, dim)
        self.out = _zero_output(dim, dim)

    def forward(self, x, valid):
        h = F.glu(self.pointwise(self.norm(x)), dim=-1)
        h = self.depthwise(h.masked_fill(~valid, 0).transpose(1, 2)).transpose(1, 2)
        # Normalize each token's channels independently of other trials and time bins.
        h = self.group_norm(h.reshape(-1, h.size(-1), 1)).reshape_as(h)
        return x + self.out(F.silu(h)).masked_fill(~valid, 0)


class MultiScaleStem(nn.Module):
    def __init__(self, channels: int, kernels: list[int]):
        super().__init__()
        self.filters = nn.ModuleList(
            nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels) for k in kernels
        )
        self.out = _zero_output(channels * len(kernels), channels)

    def forward(self, raw, baseline):
        pad = (raw == PAD_VALUE).all(dim=-1, keepdim=True)
        x = raw.masked_fill(pad, 0).transpose(1, 2)
        features = torch.cat([conv(x) for conv in self.filters], dim=1).transpose(1, 2)
        return baseline + self.out(F.silu(features)).masked_fill(pad, 0)

    def after_smoothing(self, smoother, inputs, baseline):
        # Combine both paths before the shared augmentation and day adapter.
        return self(inputs[0], baseline)


class JointMultiScaleStem(MultiScaleStem):
    """Share the raw stem in TX/SBP feature order across the two channel widths."""

    def forward(self, raw, baseline):
        full = self.out.out_features
        channels = raw.size(-1)
        if channels == full:
            return super().forward(raw, baseline)
        # Embed each T12 feature bank into the corresponding wider T15 bank.
        pad = (raw == PAD_VALUE).all(dim=-1, keepdim=True)
        banks = raw.unflatten(-1, (2, channels // 2))
        wide = F.pad(banks, (0, (full - channels) // 2)).flatten(-2).masked_fill(pad, PAD_VALUE)
        residual = super().forward(wide, torch.zeros_like(wide))
        return baseline + residual.unflatten(-1, (2, full // 2))[..., :channels // 2].flatten(-2)


def _forward_block(layer, x, attn_mask, timestamp, *, valid):
    # BIT's two pretrained residuals surround the new convolution.
    x = x + layer.attn(layer.ln1(x), attn_mask, timestamp if layer.use_rope else None)
    x = layer.temporal_conv(x, valid)
    return x + layer.mlp(layer.ln2(x))


def _encode_batch(enc, spikes, spikes_mask, spikes_timestamp, dataset_name, targets, force_mask):
    # Follow NeuralEncoder.forward, carrying BIT's actual post-patching mask to each residual.
    spikes = enc.smooth_and_noise(spikes.masked_fill(~spikes_mask.bool().unsqueeze(-1), PAD_VALUE))
    x, mask, ts, target_mask, targets = enc.embedder(
        spikes, spikes_mask, spikes_timestamp, dataset_name, targets, force_mask
    )
    t = x.shape[1]
    context = enc.context_mask[:t, :t]
    attn_mask = torch.eye(t, device=x.device, dtype=context.dtype) | (context & mask.unsqueeze(1))
    valid = mask.bool().unsqueeze(-1)
    for layer in enc.layers:
        x = layer(x, attn_mask=attn_mask, timestamp=ts, valid=valid)
    return enc.out_proj(enc.out_norm(x)), mask, ts, target_mask, targets


def _forward(enc, spikes, spikes_mask, spikes_timestamp, dataset_name=None, targets=None, force_mask=True):
    if enc.training or (force_mask and enc.embedder.mask_active):
        return _encode_batch(enc, spikes, spikes_mask, spikes_timestamp, dataset_name, targets, force_mask)

    # BIT casts Q/K/V to bf16. Even a correctly masked padded attention call can round
    # differently from a single-trial call. Evaluate each trial at its native length.
    batch, bins = spikes_mask.shape
    patch = enc.embedder.patch_size
    tokens = (bins + patch - 1) // patch
    # BIT's collators right-pad; keeping the last valid index also tolerates mask holes.
    positions = torch.arange(1, bins + 1, device=spikes.device)
    lengths = (positions * spikes_mask.bool()).amax(dim=1).tolist()
    if batch == 1 and lengths[0] == bins:
        return _encode_batch(enc, spikes, spikes_mask, spikes_timestamp, dataset_name, targets, force_mask)

    adapter = find_day_adapter(enc)
    days = adapter._current_day_idx if adapter is not None else None
    if days is not None:
        days = torch.as_tensor(days).reshape(-1).expand(batch)

    # Keep BIT's values at padded queries too (some downstream heads pool them).
    # Only a ragged batch needs this pass; a lone unpadded trial takes the fast path above.
    padded = None
    if min(lengths) < bins:
        padded = _encode_batch(enc, spikes, spikes_mask, spikes_timestamp, dataset_name, targets, force_mask)

    rows = []
    for i, length in enumerate(lengths):
        row = slice(i, i + 1)
        if length == 0:
            rows.append(tuple(v[row] if v is not None else None for v in padded))
            continue
        with adapter.using(days[row]) if days is not None else nullcontext():
            h, mask, ts, target_mask, y = _encode_batch(
                enc, spikes[row, :length], spikes_mask[row, :length], spikes_timestamp[row, :length],
                dataset_name.reshape(-1).expand(batch)[row] if dataset_name is not None else None,
                targets[row, :length] if targets is not None else None, force_mask,
            )
        if h.size(1) < tokens:
            h = torch.cat((h, padded[0][row, h.size(1):]), dim=1)
        rows.append((h, mask, ts, target_mask, y))

    if padded is not None:
        return torch.cat([r[0] for r in rows]), *padded[1:]
    hs, masks, times, _, ys = zip(*rows)
    return torch.cat(hs), torch.cat(masks), torch.cat(times), None, torch.cat(ys) if targets is not None else None


def _modules(enc) -> nn.ModuleDict:
    """Sidecar names are independent of augmentation and day-adapter wrapper depth."""
    parts = nn.ModuleDict({"blocks": nn.ModuleList(layer.temporal_conv for layer in enc.layers)})
    if hasattr(enc, "temporal_stem"):
        parts["stem"] = enc.temporal_stem
    return parts


def install_temporal_frontend(model, preset: str, dataset_idx: int | None = 0) -> dict:
    enc = _neural_encoder(model)
    if hasattr(enc, "temporal_preset"):
        raise RuntimeError("a temporal frontend is already installed")
    cfg = yaml.safe_load(REGISTRY.read_text())["temporal_frontend"][preset]
    ref = enc.out_norm.weight
    # Insert at the Gaussian, inside any already-installed augmentation/day wrappers.
    parent, name = enc, "smooth_and_noise"
    smooth = getattr(parent, name)
    while hasattr(smooth, "inner") and not isinstance(smooth, PadMaskedSmoothing):
        parent, name, smooth = smooth, "inner", smooth.inner
    if not isinstance(smooth, PadMaskedSmoothing):
        smooth = PadMaskedSmoothing(smooth)
    # Constructors initialize on CPU. Keep the paired seed for the downstream CTC head and dropout.
    with torch.random.fork_rng(devices=[]):
        for layer in enc.layers:
            layer.temporal_conv = ConformerConv(enc.hidden_size, cfg["block_kernel"]).to(ref)
            layer.forward = MethodType(_forward_block, layer)
        if cfg["stem_kernels"]:
            # Own the parameters on the encoder so slim keys also survive wrapper changes.
            stem = JointMultiScaleStem if dataset_idx is None else MultiScaleStem
            enc.temporal_stem = stem(_raw_channel_dim(enc, dataset_idx or 0), cfg["stem_kernels"]).to(ref)
            smooth.register_forward_hook(enc.temporal_stem.after_smoothing)
    setattr(parent, name, smooth)
    enc.temporal_preset = preset
    enc.forward = MethodType(_forward, enc)
    return {"preset": preset, "blocks": len(enc.layers), "stem_kernels": cfg["stem_kernels"],
            "params": sum(p.numel() for p in _modules(enc).parameters())}


def is_frontend_key(name: str) -> bool:
    return "temporal_conv" in name.split(".") or "temporal_stem" in name.split(".")


def save_frontend(model, directory: Path) -> None:
    enc = _neural_encoder(model)
    path = directory / CHECKPOINT
    if not hasattr(enc, "temporal_preset"):
        path.unlink(missing_ok=True)  # BEST can be reused by a later baseline run.
        return
    state = {k: v.detach().cpu() for k, v in _modules(enc).state_dict().items()}
    torch.save({"preset": enc.temporal_preset, "state": state}, path)


def load_frontend(model, path: Path) -> None:
    enc = _neural_encoder(model)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["preset"] != enc.temporal_preset:
        raise ValueError(f"{path}: saved preset {saved['preset']!r} differs from {enc.temporal_preset!r}")
    modules = _modules(enc)
    state, own = saved["state"], modules.state_dict()
    missing = own.keys() - state.keys()
    extra = state.keys() - own.keys()
    shapes = {k: (tuple(state[k].shape), tuple(own[k].shape))
              for k in own.keys() & state.keys() if state[k].shape != own[k].shape}
    if missing or extra or shapes:
        raise ValueError(f"{path}: temporal frontend keys or shapes differ: missing={sorted(missing)}, "
                         f"unexpected={sorted(extra)}, shape (saved, expected)={shapes}")
    modules.load_state_dict(state, strict=True)


def install_from_init(model, preset: str, dataset_idx: int | None, init: Path | None) -> dict:
    """SSL/core checkpoints start at identity. A trained Stage-1 frontend must load in full."""
    report = install_temporal_frontend(model, preset, dataset_idx)
    report["loaded_from_init"] = False
    if init is None:
        return report
    path = init / CHECKPOINT
    if path.exists():
        load_frontend(model, path)
        report["loaded_from_init"] = True
    elif (init / "meta.json").exists():
        run = json.loads((init / "meta.json").read_text()).get("run", {})
        if run.get("temporal_frontend"):
            raise FileNotFoundError(f"{path}: Stage-1 metadata records a trained temporal frontend")
    return report

#!/usr/bin/env python
"""End-to-End Shared Low-Rank Lie-Algebra Drift Manifold on SO(D) (T12 256-ch & T15 512-ch).

Pools past training sessions (d = 0..past_days-1) to jointly learn a shared rank-r Lie-algebra drift manifold
end-to-end on a frozen early-days base encoder M0 (BIT-test is NEVER touched):

    Omega_d = Omega_base + sum_{j=1}^r c_{d,j} B_j      (B_j in so(D))
    shift_d = shift_base + sum_{j=1}^r c_{d,j} U_sh,j
    scale_d = scale_base + sum_{j=1}^r c_{d,j} U_sc,j

Then freezes {B_j, U_sh, U_sc} permanently and runs 4 strictly causal tests on UNSEEN FUTURE days:
  1. True Subspace Ceiling: optimize ONLY the r scalar coordinates c_d on full future-day train splits vs
     random r-D null ceiling vs full D*(D-1)/2 + 2D SO(D) oracle.
  2. Clean Drift Physics: geodesic MSD(dt) scaling exponent beta and lag-1 step autocorrelation across the
     entire chronological span (119 days on T12; 611 days / 20 months on T15).
  3. Few-Shot Supervised Traversal (N in {1, 3, 5, 10, 20, 50} labeled sentences/day):
     BOTH fixed-anchor (start = c_{anchor}) AND rolling online (start = previous day's adapted c_{d-1}),
     comparing coupled r-D manifold vs decoupled 3r-D vs random r-D null vs unconstrained full SO(D).
  4. Zero-Label (Unsupervised) Test-Time Traversal via confidence-filtered CTC self-training (`pseudo_ctc`),
     both fixed-anchor and rolling online.

Usage (T15 on PC RTX 4070):
    /home/molin/bit-rescore/env/bin/python scripts/shared_lie_manifold.py \
        --dataset brandman_2024_text --data-dir /mnt/bigd/bit-e2e/data/raw \
        --init /mnt/bigd/bit-e2e/checkpoints/ssl_human/BEST_core \
        --base-days 10 --past-days 30 --m0-epochs 100 --epochs 30 --ranks 4 8 \
        --batch-size 32 --device cuda \
        --out /mnt/bigd/bit-e2e/results/mechinterp/phase2/shared_lie_manifold_t15
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))
sys.path.insert(0, str(ROOT / "scripts"))

import longitudinal_drift_traversal as ldt  # noqa: E402
import longitudinal_geodesic_drift as lgd  # noqa: E402
import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import day_adapter, subword_ctc  # noqa: E402
from bit_experiments.t12_data import load_cache  # noqa: E402


def say(msg: str) -> None:
    print(f"[lie-manifold {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Shared Lie-Generator Manifold

class SharedLieDriftManifold(nn.Module):
    """Jointly learned rank-r Lie-algebra drift manifold on SO(D) + shift + channel log-scale."""

    def __init__(
        self,
        num_days: int,
        dim: int = 256,
        rank: int = 8,
        l2_gen: float = 5e-4,
        l2_coord: float = 1e-3,
        lambda_smooth: float = 1e-2,
    ):
        super().__init__()
        self.num_days = int(num_days)
        self.dim = int(dim)
        self.rank = int(rank)
        self.l2_gen = float(l2_gen)
        self.l2_coord = float(l2_coord)
        self.lambda_smooth = float(lambda_smooth)

        # Shared base state + r shared drift generators
        self.base_skew_raw = nn.Parameter(torch.zeros(dim, dim))
        self.base_shift = nn.Parameter(torch.zeros(dim))
        self.base_scale = nn.Parameter(torch.zeros(dim))

        # Small symmetry-breaking init for shared generators (zero coords -> exact identity at step 0)
        self.gen_skew_raw = nn.Parameter(torch.randn(rank, dim, dim) * 2e-3)
        self.gen_shift = nn.Parameter(torch.randn(rank, dim) * 2e-3)
        self.gen_scale = nn.Parameter(torch.randn(rank, dim) * 2e-3)

        # Per-day low-dimensional drift coordinates c_d in R^r
        self.coords = nn.Parameter(torch.zeros(num_days, rank))
        self._current_day_idx: torch.Tensor | None = None

    @contextlib.contextmanager
    def using(self, day_idx: torch.Tensor | None):
        prev = self._current_day_idx
        self._current_day_idx = day_idx
        try:
            yield
        finally:
            self._current_day_idx = prev

    def generators(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_rot = self.gen_skew_raw - self.gen_skew_raw.transpose(-1, -2)
        return B_rot, self.gen_shift, self.gen_scale

    def base_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sk = self.base_skew_raw - self.base_skew_raw.transpose(-1, -2)
        return sk, self.base_shift, self.base_scale

    def day_params(self, unique_days: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.coords.index_select(0, unique_days).float()  # (U, r)
        B_rot, B_sh, B_sc = self.generators()
        sk0, sh0, sc0 = self.base_params()
        sk = sk0.unsqueeze(0) + torch.einsum("ur,rij->uij", c, B_rot.float())
        sh = sh0.unsqueeze(0) + torch.einsum("ur,rd->ud", c, B_sh.float())
        sc = sc0.unsqueeze(0) + torch.einsum("ur,rd->ud", c, B_sc.float())
        return sk, sh, sc

    def reg_loss(self) -> torch.Tensor:
        B_rot, B_sh, B_sc = self.generators()
        sk0, sh0, sc0 = self.base_params()
        reg_g = self.l2_gen * (
            (B_rot ** 2).mean() + (B_sh ** 2).mean() + (B_sc ** 2).mean()
            + (sk0 ** 2).mean() + (sh0 ** 2).mean() + (sc0 ** 2).mean()
        )
        reg_c = self.l2_coord * (self.coords ** 2).mean()
        if self.num_days > 1 and self.lambda_smooth > 0:
            diff = self.coords[1:] - self.coords[:-1]
            reg_sm = self.lambda_smooth * (diff ** 2).mean()
        else:
            reg_sm = self.coords.new_zeros(())
        return reg_g + reg_c + reg_sm

    def forward(self, x: torch.Tensor, day_idx: torch.Tensor | None = None) -> torch.Tensor:
        d_idx = self._current_day_idx if day_idx is None else day_idx
        if d_idx is None:
            return x
        d_idx = torch.as_tensor(d_idx, device=x.device, dtype=torch.long).reshape(-1)
        if d_idx.numel() == 1 and x.shape[0] > 1:
            d_idx = d_idx.expand(x.shape[0])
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
        with torch.autocast(device_type=x.device.type, enabled=False):
            sk_u, sh_u, sc_u = self.day_params(uniq)
            rots_u = torch.matrix_exp(sk_u.cpu()).to(sk_u.device) if sk_u.device.type == "mps" else torch.matrix_exp(sk_u)
            rot_b = rots_u.index_select(0, inv)
            sh_b = sh_u.index_select(0, inv).unsqueeze(1)
            sc_b = sc_u.index_select(0, inv).clamp(-2.0, 2.0).exp().unsqueeze(1)
            yv = (sc_b * torch.bmm(xv - sh_b, rot_b)).to(orig_dtype)
        if all_valid:
            return yv
        out = x.clone()
        out[v_pos] = yv
        return out

    @torch.no_grad()
    def export_numpy(self) -> dict[str, np.ndarray]:
        B_rot, B_sh, B_sc = self.generators()
        sk0, sh0, sc0 = self.base_params()
        c = self.coords.detach().float().cpu().numpy().astype(np.float64)
        B_r = B_rot.detach().float().cpu().numpy().astype(np.float64)
        B_s = B_sh.detach().float().cpu().numpy().astype(np.float64)
        B_c = B_sc.detach().float().cpu().numpy().astype(np.float64)
        b_sk = sk0.detach().float().cpu().numpy().astype(np.float64)
        b_sh = sh0.detach().float().cpu().numpy().astype(np.float64)
        b_sc = sc0.detach().float().cpu().numpy().astype(np.float64)
        skews = b_sk[None] + np.einsum("dr,rij->dij", c, B_r)
        shifts = b_sh[None] + c @ B_s
        scales = b_sc[None] + c @ B_c
        return {
            "base_skew": b_sk,
            "base_shift": b_sh,
            "base_scale": b_sc,
            "B_rot": B_r,
            "B_sh": B_s,
            "B_sc": B_c,
            "coords": c,
            "skews": skews,
            "shifts": shifts,
            "scales": scales,
        }


def make_random_generators_like(exported: dict[str, np.ndarray], seed: int = 777) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate random skew/shift/scale generators matched exactly in per-component norm to `exported`."""
    rng = np.random.default_rng(seed)
    B_r, B_s, B_c = exported["B_rot"], exported["B_sh"], exported["B_sc"]
    r, d, _ = B_r.shape
    out_r = np.zeros_like(B_r)
    out_s = np.zeros_like(B_s)
    out_c = np.zeros_like(B_c)
    for j in range(r):
        G = rng.standard_normal((d, d))
        W = 0.5 * (G - G.T)
        out_r[j] = W * (np.linalg.norm(B_r[j], "fro") / max(1e-12, np.linalg.norm(W, "fro")))
        vs = rng.standard_normal(d)
        out_s[j] = vs * (np.linalg.norm(B_s[j]) / max(1e-12, np.linalg.norm(vs)))
        vc = rng.standard_normal(d)
        out_c[j] = vc * (np.linalg.norm(B_c[j]) / max(1e-12, np.linalg.norm(vc)))
    return out_r, out_s, out_c


# ---------------------------------------------------------------- Fitting routines

def fit_shared_lie_manifold(
    label: str,
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    past_train_rows: list[dict],
    val_by_day: dict[int, list[dict]],
    num_past_days: int,
    dim: int,
    rank: int,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict]:
    """End-to-end training of SharedLieDriftManifold strictly on past days 0..num_past_days-1."""
    t0 = time.time()
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    torch.manual_seed(seed + rank)
    manifold = SharedLieDriftManifold(
        num_days=num_past_days, dim=dim, rank=rank, l2_gen=5e-4, l2_coord=1e-3, lambda_smooth=1e-2
    ).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, manifold)

    opt = torch.optim.AdamW(
        [
            {"params": [manifold.base_skew_raw, manifold.base_shift, manifold.base_scale,
                        manifold.gen_skew_raw, manifold.gen_shift, manifold.gen_scale], "lr": lr},
            {"params": [manifold.coords], "lr": lr * 5.0},
        ],
        weight_decay=0.0,
    )
    steps_per_ep = max(1, math.ceil(len(past_train_rows) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr * 5.0], total_steps=max(1, epochs * steps_per_ep), pct_start=0.1, div_factor=10.0
    )

    rng = random.Random(seed + rank)
    best_cer = float("inf")
    best_ep = 0
    best_export = None
    past_val_all = [r for d in range(num_past_days) for r in val_by_day.get(d, [])]

    try:
        for ep in range(1, epochs + 1):
            manifold.train()
            order = list(range(len(past_train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_rows = [past_train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(batch_rows, tok, dataset_idx, device)
                with manifold.using(b["day_idx"]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    h, m, *_ = frozen_ndt.encoder(
                        b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                    )
                    lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                in_lens = m.sum(dim=1).to(torch.long)
                tgt_lens = b["target_lengths"]
                valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
                if not bool(valid.any()):
                    continue
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                loss = lgd._ctc_loss_safe(
                    lp.index_select(0, idx), b["targets"].index_select(0, idx),
                    in_lens.index_select(0, idx), tgt_lens.index_select(0, idx),
                ) + manifold.reg_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(manifold.parameters(), 5.0)
                opt.step()
                sched.step()

            if ep % 5 == 0 or ep == epochs:
                manifold.eval()
                hyps, refs = [], []
                with torch.no_grad():
                    for i in range(0, len(past_val_all), batch_size):
                        b = s1.collate_ctc(past_val_all[i : i + batch_size], tok, dataset_idx, device)
                        with manifold.using(b["day_idx"]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            h, m, *_ = frozen_ndt.encoder(
                                b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                            )
                            lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                        hyps.extend(subword_ctc.greedy_ctc_decode(lp, m.sum(dim=1).to(torch.long), tok))
                        refs.extend(b["sentences"])
                res = subword_ctc.score_ctc_predictions(refs, hyps)
                if res["cer"] < best_cer:
                    best_cer = res["cer"]
                    best_ep = ep
                    best_export = manifold.export_numpy()
                say(f"[{label}] ep {ep:2d}/{epochs} | past val CER={res['cer']*100:.2f}% WER={res['wer']*100:.2f}% "
                    f"(best {best_cer*100:.2f}% @ep{best_ep}, {time.time()-t0:.0f}s)")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth

    assert best_export is not None
    info = {
        "rank": rank,
        "dim": dim,
        "best_epoch": best_ep,
        "best_past_val_cer": round(best_cer, 4),
        "mean_skew_fro": round(float(np.mean([np.linalg.norm(s, "fro") for s in best_export["skews"]])), 3),
        "seconds": round(time.time() - t0, 1),
    }
    return best_export, info


def fit_future_full_so_oracle(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    train_by_day: dict[int, list[dict]],
    val_by_day: dict[int, list[dict]],
    future_days: list[int],
    dim: int,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit independent unconstrained full-SO(D) oracle adapters on unseen future days' full train splits."""
    t0 = time.time()
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    day_to_local = {d: i for i, d in enumerate(future_days)}
    n_f = len(future_days)
    rows_all = []
    for d in future_days:
        loc = day_to_local[d]
        for r in train_by_day[d]:
            rows_all.append({**r, "day_idx": loc})

    adapter = day_adapter.OrthogonalDayAdapter(num_days=n_f, dim=dim, scale_mode="channel", l2_identity=1e-4).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, math.ceil(len(rows_all) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    rng = random.Random(seed)
    best_cer = {d: float("inf") for d in future_days}
    best_params: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    try:
        for ep in range(1, epochs + 1):
            adapter.train()
            order = list(range(len(rows_all)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                chunk = [rows_all[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(chunk, tok, dataset_idx, device)
                with adapter.using(b["day_idx"]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    h, m, *_ = frozen_ndt.encoder(
                        b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                    )
                    lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                in_lens = m.sum(dim=1).to(torch.long)
                tgt_lens = b["target_lengths"]
                valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
                if not bool(valid.any()):
                    continue
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                loss = lgd._ctc_loss_safe(
                    lp.index_select(0, idx), b["targets"].index_select(0, idx),
                    in_lens.index_select(0, idx), tgt_lens.index_select(0, idx),
                ) + adapter.reg_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
                opt.step()
                sched.step()

            if ep % 5 == 0 or ep == epochs:
                adapter.eval()
                with torch.no_grad():
                    for d in future_days:
                        loc = day_to_local[d]
                        vrows = val_by_day.get(d, [])
                        if not vrows:
                            if ep == epochs:
                                raw = adapter.skew_raw[loc].detach().float().cpu().numpy()
                                best_params[d] = (
                                    (raw - raw.T).astype(np.float64),
                                    adapter.shift[loc].detach().float().cpu().numpy().astype(np.float64),
                                    adapter.log_scale[loc].detach().float().cpu().numpy().astype(np.float64),
                                )
                            continue
                        b = s1.collate_ctc([{**r, "day_idx": loc} for r in vrows], tok, dataset_idx, device)
                        with adapter.using(b["day_idx"]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            h, m, *_ = frozen_ndt.encoder(
                                b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                            )
                            lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                        hyps = subword_ctc.greedy_ctc_decode(lp, m.sum(dim=1).to(torch.long), tok)
                        cer = subword_ctc.score_ctc_predictions(b["sentences"], hyps)["cer"]
                        if cer < best_cer[d]:
                            best_cer[d] = cer
                            raw = adapter.skew_raw[loc].detach().float().cpu().numpy()
                            best_params[d] = (
                                (raw - raw.T).astype(np.float64),
                                adapter.shift[loc].detach().float().cpu().numpy().astype(np.float64),
                                adapter.log_scale[loc].detach().float().cpu().numpy().astype(np.float64),
                            )
                if ep % 10 == 0 or ep == epochs:
                    valid_cers = [best_cer[d] for d in future_days if val_by_day.get(d)]
                    say(f"[Full SO({dim}) oracle] ep {ep:2d}/{epochs} | mean future day CER={np.mean(valid_cers)*100:.2f}% ({time.time()-t0:.0f}s)")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
    return best_params


def fit_future_subspace_ceiling(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    day_train_rows: list[dict],
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.08,
    target_steps: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the supplied day adapter by epochs, or to an exact Adam update budget."""
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter_mod = adapter_mod.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter_mod)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)
    rng = random.Random(42)

    try:
        adapter_mod.train()
        epoch = steps = 0
        while (epoch < epochs if target_steps is None else steps < target_steps):
            epoch += 1
            before = steps
            order = list(range(len(day_train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                chunk = [day_train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(chunk, tok, dataset_idx, device)
                d0 = torch.zeros_like(b["day_idx"])
                with adapter_mod.using(d0), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    h, m, *_ = frozen_ndt.encoder(
                        b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                    )
                    lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                in_lens = m.sum(dim=1).to(torch.long)
                tgt_lens = b["target_lengths"]
                valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
                if not bool(valid.any()):
                    continue
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                loss = lgd._ctc_loss_safe(
                    lp.index_select(0, idx), b["targets"].index_select(0, idx),
                    in_lens.index_select(0, idx), tgt_lens.index_select(0, idx),
                ) + adapter_mod.reg_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter_mod.parameters(), 2.0)
                opt.step()
                steps += 1
                if steps == target_steps:
                    break
            if target_steps is not None and steps == before:
                raise ValueError("No valid CTC targets for this day-adapter fit")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth

    return adapter_mod.export_numpy()


# ---------------------------------------------------------------- Dataset loader

def load_chronological_dataset(dataset_name: str, data_dir: Path, cache: Path | None) -> dict[str, list[dict]]:
    if dataset_name == "willett_2023_text":
        assert cache is not None and cache.exists(), f"Missing T12 cache: {cache}"
        ds = load_cache(cache)
    elif dataset_name == "brandman_2024_text":
        from data.brandman_2024_text.prepare_data import load_data

        ds = load_data(data_dir=str(data_dir / "brandman_2024_text"), features=["tx1", "spikePow"])
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    ds.pop("test", None)     # BIT-test strictly locked!
    ds.pop("holdout", None)
    return ds


# ---------------------------------------------------------------- Main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("willett_2023_text", "brandman_2024_text"), default="willett_2023_text")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/t12_b2t24_cache.h5")
    ap.add_argument("--init", type=Path, default=ROOT / "checkpoints/ssl_human/BEST_core")
    ap.add_argument("--m0-ckpt", type=Path, default=None, help="Optional cached M0 checkpoint; trains & saves if missing")
    ap.add_argument("--m0-epochs", type=int, default=100, help="Epochs to train base M0 if no cached ckpt exists")
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--epochs", type=int, default=30, help="Epochs to fit shared Lie manifold on past days")
    ap.add_argument("--oracle-epochs", type=int, default=30, help="Epochs for full-SO(D) future oracle")
    ap.add_argument("--ceiling-epochs", type=int, default=15, help="Epochs to fit future-day scalar coordinates for subspace ceiling")
    ap.add_argument("--fewshot-steps", type=int, default=25)
    ap.add_argument("--unsup-steps", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--m0-lr", type=float, default=5e-4)
    ap.add_argument("--base-days", type=int, default=6)
    ap.add_argument("--past-days", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "results/mechinterp/phase2/shared_lie_manifold")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.resolve()
    cache_path = args.cache.resolve() if args.cache else None
    init_dir = args.init.resolve()
    m0_ckpt = args.m0_ckpt.resolve() if args.m0_ckpt else (out / "m0_ckpt.pt")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = load_chronological_dataset(args.dataset, data_dir, cache_path)
    dim = int(ds["train"][0]["spikes"].shape[1])
    full_so_params = dim * (dim - 1) // 2 + 2 * dim

    train_by_day: dict[int, list[dict]] = {}
    val_by_day: dict[int, list[dict]] = {}
    day_ordinals: dict[int, int] = {}
    for r in ds["train"]:
        d = int(r["day_idx"])
        train_by_day.setdefault(d, []).append(r)
        day_ordinals[d] = lgd.parse_day_ordinal(r["day"])
    for r in ds["val"]:
        d = int(r["day_idx"])
        val_by_day.setdefault(d, []).append(r)
        if d not in day_ordinals:
            day_ordinals[d] = lgd.parse_day_ordinal(r["day"])

    all_days = sorted(train_by_day)
    num_days = len(all_days)
    assert all_days == list(range(num_days)), f"Expected contiguous day indices 0..{num_days-1}"
    ordinals = np.array([day_ordinals[d] for d in all_days], dtype=np.float64)
    dates = [dt.date.fromordinal(int(o)).isoformat() for o in ordinals]

    base_days = list(range(args.base_days))
    past_days = list(range(args.past_days))
    future_days = list(range(args.past_days, num_days))
    anchor_day = args.past_days - 1
    n_future_val = sum(len(val_by_day.get(d, [])) for d in future_days)

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX[args.dataset])

    say(f"Dataset={args.dataset} (D={dim}, full SO({dim})={full_so_params:,}p) | Device={device} | "
        f"{num_days} days ({dates[0]}..{dates[-1]}, {int(ordinals[-1]-ordinals[0])}d span) | "
        f"base=0..{base_days[-1]} | past=0..{anchor_day} | future={future_days[0]}..{future_days[-1]} ({n_future_val} val trials)")

    # ---------------- Stage 0: Load or train base encoder M0 on base_days ----------------
    if m0_ckpt.exists():
        say(f"Loading cached M0 from {m0_ckpt}")
        m0_ndt, m0_head = lgd.build_ctc_model(init_dir, tok, device, seed=args.seed, dataset_name=args.dataset)
        ck = torch.load(m0_ckpt, map_location=device, weights_only=False)
        m0_ndt.encoder.load_state_dict(ck["encoder"])
        m0_head.load_state_dict(ck["head"])
        m0_info = ck["info"]
    else:
        say(f"=== STAGE 0: Training base encoder M0 on early days 0..{base_days[-1]} ({args.m0_epochs} ep) ===")
        base_tr = [r for d in base_days for r in train_by_day[d]]
        base_va = [r for d in base_days for r in val_by_day.get(d, [])]
        m0_ndt, m0_head, m0_info = lgd.train_era_encoder(
            f"M0(d0..{base_days[-1]})", base_tr, base_va, init_dir, tok, dataset_idx, device,
            epochs=args.m0_epochs, batch_size=args.batch_size, lr=args.m0_lr, seed=args.seed, dataset_name=args.dataset,
        )
        torch.save({"encoder": m0_ndt.encoder.state_dict(), "head": m0_head.state_dict(), "info": m0_info}, m0_ckpt)
    ldt._freeze_model(m0_ndt, m0_head)

    zeros_sk = np.zeros((dim, dim), dtype=np.float64)
    zeros_v = np.zeros(dim, dtype=np.float64)
    raw_base = ldt.eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in base_days}, base_days, tok, dataset_idx, device
    )
    raw_future = ldt.eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in future_days}, future_days, tok, dataset_idx, device
    )
    say(f"Unadapted M0 drift: base d0..{base_days[-1]} CER={raw_base['cer']*100:.2f}% -> unseen future d{future_days[0]}..{future_days[-1]} CER={raw_future['cer']*100:.2f}%")

    # ---------------- Full-SO(D) future oracle (exact upper bound!) ----------------
    oracle_npz = out / "future_full_oracle.npz"
    if oracle_npz.exists():
        zo = np.load(oracle_npz)
        full_oracle_params = {d: (zo["skews"][i], zo["shifts"][i], zo["scales"][i]) for i, d in enumerate(future_days)}
    else:
        say(f"=== Fitting full SO({dim}) ({full_so_params:,}p/day) oracle on unseen future days ===")
        full_oracle_params = fit_future_full_so_oracle(
            m0_ndt, m0_head, train_by_day, val_by_day, future_days, dim, tok, dataset_idx, device,
            epochs=args.oracle_epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        )
        np.savez_compressed(
            oracle_npz,
            skews=np.stack([full_oracle_params[d][0] for d in future_days]),
            shifts=np.stack([full_oracle_params[d][1] for d in future_days]),
            scales=np.stack([full_oracle_params[d][2] for d in future_days]),
        )
    oracle_future = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, full_oracle_params, future_days, tok, dataset_idx, device)
    say(f"Full SO({dim}) oracle on unseen future days: CER={oracle_future['cer']*100:.2f}% WER={oracle_future['wer']*100:.2f}%")

    past_train_rows = [r for d in past_days for r in train_by_day[d]]
    results_by_rank: dict[str, dict] = {}

    for rank in args.ranks:
        say(f"=== RANK r={rank}: End-to-End Shared Lie-Algebra Manifold on past days 0..{anchor_day} ===")
        cache_npz = out / f"manifold_r{rank}.npz"
        if cache_npz.exists():
            z = np.load(cache_npz, allow_pickle=True)
            exp = {k: z[k] for k in ("base_skew", "base_shift", "base_scale", "B_rot", "B_sh", "B_sc", "coords", "skews", "shifts", "scales")}
            fit_info = json.loads(str(z["info_json"]))
            say(f"Loaded cached manifold r={rank} (past val CER={fit_info['best_past_val_cer']*100:.2f}%)")
        else:
            exp, fit_info = fit_shared_lie_manifold(
                f"LieManifold(r={rank})", m0_ndt, m0_head, past_train_rows, val_by_day, args.past_days,
                dim, rank, tok, dataset_idx, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            )
            np.savez_compressed(cache_npz, **exp, info_json=json.dumps(fit_info))

        sk_anc, sh_anc, sc_anc = exp["skews"][anchor_day], exp["shifts"][anchor_day], exp["scales"][anchor_day]
        B_r, B_s, B_c = exp["B_rot"], exp["B_sh"], exp["B_sc"]
        B_rand = make_random_generators_like(exp, seed=700 + rank)

        hold_fut = ldt.eval_day_dict(
            m0_ndt, m0_head, val_by_day, {d: (sk_anc, sh_anc, sc_anc) for d in future_days}, future_days, tok, dataset_idx, device
        )
        say(f"[r={rank}] Hold anchor d{anchor_day} on future d{future_days[0]}..{future_days[-1]}: "
            f"CER={hold_fut['cer']*100:.2f}% WER={hold_fut['wer']*100:.2f}% (mean past ||log Q||_F={fit_info['mean_skew_fro']:.2f})")

        # --- Test 1: True Subspace Ceiling on unseen future days ---
        ceil_coupled, ceil_decoupled, ceil_random = {}, {}, {}
        for d in future_days:
            ad_c = ldt.SubspaceDriftAdapter(sk_anc, sh_anc, sc_anc, B_r, B_s, B_c, decoupled=False, l2_trust=1e-3)
            ceil_coupled[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_c, tok, dataset_idx, device,
                epochs=args.ceiling_epochs, batch_size=args.batch_size, lr=0.08,
            )
            ad_d = ldt.SubspaceDriftAdapter(sk_anc, sh_anc, sc_anc, B_r, B_s, B_c, decoupled=True, l2_trust=1e-3)
            ceil_decoupled[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_d, tok, dataset_idx, device,
                epochs=args.ceiling_epochs, batch_size=args.batch_size, lr=0.08,
            )
            ad_rnd = ldt.SubspaceDriftAdapter(sk_anc, sh_anc, sc_anc, *B_rand, decoupled=False, l2_trust=1e-3)
            ceil_random[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_rnd, tok, dataset_idx, device,
                epochs=args.ceiling_epochs, batch_size=args.batch_size, lr=0.08,
            )
        r_ceil_c = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_coupled, future_days, tok, dataset_idx, device)
        r_ceil_d = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_decoupled, future_days, tok, dataset_idx, device)
        r_ceil_rnd = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_random, future_days, tok, dataset_idx, device)
        say(f"[r={rank} CEILING] coupled ({rank}p) CER={r_ceil_c['cer']*100:.2f}% | decoupled ({3*rank}p) CER={r_ceil_d['cer']*100:.2f}% | "
            f"random ({rank}p) CER={r_ceil_rnd['cer']*100:.2f}% | full oracle ({full_so_params:,}p)={oracle_future['cer']*100:.2f}%")

        # --- Test 2: Clean Drift Physics across entire timeline ---
        clean_skews = np.concatenate([exp["skews"], np.stack([ceil_coupled[d][0] for d in future_days], axis=0)], axis=0)
        clean_shifts = np.concatenate([exp["shifts"], np.stack([ceil_coupled[d][1] for d in future_days], axis=0)], axis=0)
        clean_scales = np.concatenate([exp["scales"], np.stack([ceil_coupled[d][2] for d in future_days], axis=0)], axis=0)
        clean_Qs = np.stack([lgd.so_exp(clean_skews[d]) for d in all_days], axis=0)

        p_dt, p_g2, p_s2, p_c2 = [], [], [], []
        for i in range(num_days):
            for j in range(i + 1, num_days):
                p_dt.append(float(ordinals[j] - ordinals[i]))
                p_g2.append(ldt.so_geodesic_dist(clean_Qs[i], clean_Qs[j]) ** 2)
                p_s2.append(float(np.linalg.norm(clean_shifts[j] - clean_shifts[i]) ** 2))
                p_c2.append(float(np.linalg.norm(clean_scales[j] - clean_scales[i]) ** 2))
        p_dt_a, p_g2_a, p_s2_a, p_c2_a = np.array(p_dt), np.array(p_g2), np.array(p_s2), np.array(p_c2)
        pos = (p_dt_a > 0) & (p_g2_a > 1e-12)
        beta_g, _ = np.polyfit(np.log(p_dt_a[pos]), np.log(p_g2_a[pos]), 1)
        beta_s, _ = np.polyfit(np.log(p_dt_a[pos]), np.log(np.maximum(1e-12, p_s2_a[pos])), 1)
        beta_c, _ = np.polyfit(np.log(p_dt_a[pos]), np.log(np.maximum(1e-12, p_c2_a[pos])), 1)
        dist_d0 = [round(ldt.so_geodesic_dist(clean_Qs[0], clean_Qs[d]), 3) for d in all_days]

        max_lag = float(ordinals[-1] - ordinals[0])
        bin_edges = [(1, 15), (15, 45), (45, 100), (100, 200), (200, 360), (360, max_lag + 5)] if max_lag > 200 else [
            (1, 10), (10, 20), (20, 35), (35, 55), (55, 80), (80, 125)
        ]
        msd_bins = []
        for lo, hi in bin_edges:
            m = (p_dt_a >= lo) & (p_dt_a < hi)
            if m.any():
                msd_bins.append({
                    "lag_range": f"{int(lo)}-{int(hi)}d",
                    "mean_dt": round(float(p_dt_a[m].mean()), 1),
                    "n_pairs": int(m.sum()),
                    "mean_geo_dist": round(float(np.sqrt(p_g2_a[m]).mean()), 3),
                    "mean_geo_msd": round(float(p_g2_a[m].mean()), 2),
                })
        say(f"[r={rank} CLEAN PHYSICS] beta_geo={beta_g:.2f}, beta_shift={beta_s:.2f}, beta_scale={beta_c:.2f} | "
            f"dist(d0->d1)={dist_d0[1]:.2f} -> dist(d0->d{num_days-1})={dist_d0[-1]:.2f}")

        # --- Test 3a: Fixed-Anchor Few-Shot Supervised Traversal (start = anchor_day) ---
        fewshot_fixed = {}
        fewshot_rolling = {}
        methods = [
            (f"coupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=False, l2_trust=5e-2), 0.05, False),
            (f"decoupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=True, l2_trust=5e-2), 0.05, False),
            (f"random_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, *B_rand, decoupled=False, l2_trust=5e-2), 0.05, False),
            ("full_so", lambda sk, sh, sc: ldt._make_full_ortho_init(sk, sh, sc, l2_trust=5e-2), 0.002, True),
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            skey = f"N={n_shots}"
            fewshot_fixed[skey] = {}
            fewshot_rolling[skey] = {}
            supports = {}
            for d in future_days:
                rng_d = random.Random(args.seed + 2000 * d + n_shots)
                supports[d] = rng_d.sample(train_by_day[d], min(n_shots, len(train_by_day[d])))

            for mname, factory, lr_m, is_full in methods:
                ad_fix, ad_roll = {}, {}
                cur_roll = (sk_anc, sh_anc, sc_anc)
                for d in future_days:
                    ad_fix[d] = ldt.run_fewshot_traversal(
                        m0_ndt, m0_head, supports[d], factory(sk_anc, sh_anc, sc_anc), tok, dataset_idx, device,
                        steps=args.fewshot_steps, lr=lr_m, is_full_ortho=is_full,
                    )
                    cur_roll = ldt.run_fewshot_traversal(
                        m0_ndt, m0_head, supports[d], factory(*cur_roll), tok, dataset_idx, device,
                        steps=args.fewshot_steps, lr=lr_m, is_full_ortho=is_full,
                    )
                    ad_roll[d] = cur_roll
                rf = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ad_fix, future_days, tok, dataset_idx, device)
                rr = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ad_roll, future_days, tok, dataset_idx, device)
                fewshot_fixed[skey][mname] = {"cer": rf["cer"], "wer": rf["wer"]}
                fewshot_rolling[skey][mname] = {"cer": rr["cer"], "wer": rr["wer"]}

            say(f"[r={rank} Fixed  {skey:4s}] hold={hold_fut['cer']*100:.2f}% | "
                f"coupled={fewshot_fixed[skey][f'coupled_r{rank}']['cer']*100:.2f}% | "
                f"decoupled={fewshot_fixed[skey][f'decoupled_r{rank}']['cer']*100:.2f}% | "
                f"random={fewshot_fixed[skey][f'random_r{rank}']['cer']*100:.2f}% | "
                f"full={fewshot_fixed[skey]['full_so']['cer']*100:.2f}%")
            say(f"[r={rank} Roll   {skey:4s}] hold={hold_fut['cer']*100:.2f}% | "
                f"coupled={fewshot_rolling[skey][f'coupled_r{rank}']['cer']*100:.2f}% | "
                f"decoupled={fewshot_rolling[skey][f'decoupled_r{rank}']['cer']*100:.2f}% | "
                f"random={fewshot_rolling[skey][f'random_r{rank}']['cer']*100:.2f}% | "
                f"full={fewshot_rolling[skey]['full_so']['cer']*100:.2f}%")

        # --- Test 4: Zero-Label Unsupervised Traversal (Fixed + Rolling pseudo_ctc) ---
        unsup = {}
        u_specs = [
            (f"coupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=False, l2_trust=5e-2), 0.04, False),
            (f"decoupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=True, l2_trust=5e-2), 0.04, False),
            (f"random_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, *B_rand, decoupled=False, l2_trust=5e-2), 0.04, False),
            ("full_so", lambda sk, sh, sc: ldt._make_full_ortho_init(sk, sh, sc, l2_trust=5e-2), 0.0015, True),
        ]
        for mname, factory, lr_ps, is_full in u_specs:
            ps_fix, ps_roll = {}, {}
            cur_roll = (sk_anc, sh_anc, sc_anc)
            for d in future_days:
                unlabeled = [{"spikes": r["spikes"], "sentence": "", "day_idx": 0} for r in train_by_day[d]]
                ps_fix[d] = ldt.run_unsupervised_pseudo_ctc(
                    m0_ndt, m0_head, unlabeled, factory(sk_anc, sh_anc, sc_anc), tok, dataset_idx, device,
                    rounds=2, steps_per_round=max(1, args.unsup_steps // 2), lr=lr_ps, batch_size=args.batch_size, is_full_ortho=is_full,
                )
                cur_roll = ldt.run_unsupervised_pseudo_ctc(
                    m0_ndt, m0_head, unlabeled, factory(*cur_roll), tok, dataset_idx, device,
                    rounds=2, steps_per_round=max(1, args.unsup_steps // 2), lr=lr_ps, batch_size=args.batch_size, is_full_ortho=is_full,
                )
                ps_roll[d] = cur_roll
            rf = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ps_fix, future_days, tok, dataset_idx, device)
            rr = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ps_roll, future_days, tok, dataset_idx, device)
            unsup[f"fixed_pseudo_ctc · {mname}"] = {"cer": rf["cer"], "wer": rf["wer"]}
            unsup[f"rolling_pseudo_ctc · {mname}"] = {"cer": rr["cer"], "wer": rr["wer"]}
            say(f"[r={rank} Zero-label {mname:13s}] fixed={rf['cer']*100:.2f}% | rolling={rr['cer']*100:.2f}% (hold={hold_fut['cer']*100:.2f}%)")

        results_by_rank[f"r={rank}"] = {
            "fit_info": fit_info,
            "hold_anchor_future": hold_fut,
            "ceiling": {
                "coupled": {"cer": r_ceil_c["cer"], "wer": r_ceil_c["wer"]},
                "decoupled": {"cer": r_ceil_d["cer"], "wer": r_ceil_d["wer"]},
                "random": {"cer": r_ceil_rnd["cer"], "wer": r_ceil_rnd["wer"]},
            },
            "clean_physics": {
                "beta_geo": round(float(beta_g), 4),
                "beta_shift": round(float(beta_s), 4),
                "beta_scale": round(float(beta_c), 4),
                "dist_from_d0": dist_d0,
                "msd_bins": msd_bins,
            },
            "fewshot_fixed": fewshot_fixed,
            "fewshot_rolling": fewshot_rolling,
            "zero_label": unsup,
        }

    summary = {
        "dataset": args.dataset,
        "dim": dim,
        "full_so_params": full_so_params,
        "device": str(device),
        "seed": args.seed,
        "num_days": num_days,
        "dates": dates,
        "base_days": base_days,
        "past_days": past_days,
        "future_days": future_days,
        "n_future_val": n_future_val,
        "m0_info": m0_info,
        "raw_base": raw_base,
        "raw_future": raw_future,
        "oracle_future": oracle_future,
        "ranks": args.ranks,
        "results": results_by_rank,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write markdown report
    lines = [
        f"# Shared Low-Rank Lie-Algebra Drift Manifold on SO({dim}) ({args.dataset}, {num_days} Days / {int(ordinals[-1]-ordinals[0])} Days)",
        "",
        f"- **Strictly causal split (`BIT-test` locked):** Base `M0` on days `0..{base_days[-1]}` (`{dates[0]}`..`{dates[base_days[-1]]}`) | Past manifold days `0..{anchor_day}` (`{dates[0]}`..`{dates[anchor_day]}`) | Unseen future days `{future_days[0]}..{future_days[-1]}` (`{dates[future_days[0]]}`..`{dates[-1]}`, **{n_future_val} val trials**).",
        f"- **Unadapted M0 drift:** Base CER `{raw_base['cer']*100:.2f}%` → Unseen future CER **`{raw_future['cer']*100:.2f}%`** (WER `{raw_future['wer']*100:.2f}%`).",
        f"- **Full SO({dim}) Oracle ({full_so_params:,} params/day):** Unseen future CER **`{oracle_future['cer']*100:.2f}%`** (WER `{oracle_future['wer']*100:.2f}%`).",
        "",
    ]
    for rk, d in results_by_rank.items():
        r = d["fit_info"]["rank"]
        comp = full_so_params // r
        h = d["hold_anchor_future"]["cer"]
        c = d["ceiling"]
        p = d["clean_physics"]
        lines += [
            f"## Rank `{rk}` (`{r}` coupled scalars/day vs `{full_so_params:,}` full SO({dim}) = **{comp:,}× compression**)",
            "",
            f"- **Past val CER:** `{d['fit_info']['best_past_val_cer']*100:.2f}%` | Mean `||log Q||_F = {d['fit_info']['mean_skew_fro']:.2f}`",
            f"- **Clean Physics ({num_days}d / {int(ordinals[-1]-ordinals[0])}d):** $\\beta_{{\\text{{geo}}}} = {p['beta_geo']:.2f}$, $\\beta_{{\\text{{shift}}}} = {p['beta_shift']:.2f}$, $\\beta_{{\\text{{scale}}}} = {p['beta_scale']:.2f}$ | `d(0->1) = {p['dist_from_d0'][1]:.2f}` → `d(0->{num_days-1}) = {p['dist_from_d0'][-1]:.2f}`",
            f"- **Unseen Future Subspace Ceiling:** Hold `d{anchor_day}` = `{h*100:.2f}%` | **Coupled ({r}p) = `{c['coupled']['cer']*100:.2f}%`** | **Decoupled ({3*r}p) = `{c['decoupled']['cer']*100:.2f}%`** | Random ({r}p) = `{c['random']['cer']*100:.2f}%` | Full Oracle = `{oracle_future['cer']*100:.2f}%`",
            "",
            f"### Few-Shot Fixed-Anchor Traversal (start = `d{anchor_day}`)",
            "",
            f"| Shots $N$/day | Coupled ({r}p) | Decoupled ({3*r}p) | Random ({r}p) | Full SO({dim}) ({full_so_params:,}p) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            row = d["fewshot_fixed"][f"N={n_shots}"]
            lines.append(
                f"| {n_shots} | **{row[f'coupled_r{r}']['cer']*100:.2f}%** | **{row[f'decoupled_r{r}']['cer']*100:.2f}%** | "
                f"{row[f'random_r{r}']['cer']*100:.2f}% | {row['full_so']['cer']*100:.2f}% |"
            )
        lines += [
            "",
            "### Few-Shot Rolling Online Traversal (day `d` starts from day `d-1`)",
            "",
            f"| Shots $N$/day | Coupled ({r}p) | Decoupled ({3*r}p) | Random ({r}p) | Full SO({dim}) ({full_so_params:,}p) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            row = d["fewshot_rolling"][f"N={n_shots}"]
            lines.append(
                f"| {n_shots} | **{row[f'coupled_r{r}']['cer']*100:.2f}%** | **{row[f'decoupled_r{r}']['cer']*100:.2f}%** | "
                f"{row[f'random_r{r}']['cer']*100:.2f}% | {row['full_so']['cer']*100:.2f}% |"
            )
        lines += [
            "",
            "### Zero-Label Unsupervised Traversal (`pseudo_ctc`, 0 labels)",
            "",
            "| Method | Future Val CER | Future Val WER | Delta vs Hold |",
            "|---|---:|---:|---:|",
            f"| hold_d{anchor_day} (0 steps) | {h*100:.2f}% | {d['hold_anchor_future']['wer']*100:.2f}% | +0.00 pp |",
        ]
        for k_u, v_u in d["zero_label"].items():
            lines.append(f"| {k_u} | {v_u['cer']*100:.2f}% | {v_u['wer']*100:.2f}% | {(v_u['cer']-h)*100:+.2f} pp |")
        lines.append(f"| full_so_oracle ({full_so_params:,}p) | {oracle_future['cer']*100:.2f}% | {oracle_future['wer']*100:.2f}% | {(oracle_future['cer']-h)*100:+.2f} pp |")
        lines.append("")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

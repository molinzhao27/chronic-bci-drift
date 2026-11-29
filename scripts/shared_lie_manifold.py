#!/usr/bin/env python
"""End-to-End Shared Low-Rank Lie-Algebra Drift Manifold on SO(256) (T12, 24 Days).

Fixes the estimation noise floor discovered in `longitudinal_drift_traversal.py` (where fitting 24 independent
32,640-param SO(256) adapters on ~350 trials/day left ~95% null-space overfitting noise and buried the true
rotation subspace).

Instead, pools all past training days (d = 0..15, ~5,680 trials) to jointly learn a shared rank-r Lie-algebra
drift manifold end-to-end on frozen base encoder M0 (reusing cached `m0_ckpt.pt`, BIT-test NEVER touched):

    Omega_d = Omega_base + sum_{j=1}^r c_{d,j} B_j      (B_j in so(256))
    shift_d = shift_base + sum_{j=1}^r c_{d,j} U_sh,j
    scale_d = scale_base + sum_{j=1}^r c_{d,j} U_sc,j

Then freezes {B_j, U_sh, U_sc} permanently and runs 4 strictly causal tests on UNSEEN FUTURE days (d = 16..23):
  1. True Subspace Ceiling: optimize ONLY the r scalar coordinates c_d on full future-day train split vs
     random r-D manifold ceiling vs full 33k-param SO(256) oracle.
  2. Noise-Free Drift Physics: geodesic MSD(dt) scaling exponent beta and lag-1 step autocorrelation on the
     clean manifold trajectory (comparing against the noisy 24-independent-adapter baseline).
  3. Few-Shot Supervised Traversal (N in {1, 3, 5, 10, 20, 50} labeled sentences/day, starting at c_15):
     shared Lie manifold (r=4, r=8, r=8 decoupled) vs hold c_15 vs random r=8 vs full SO(256).
  4. Zero-Label (Unsupervised) Test-Time Traversal on Unseen Future Days:
     (a) Neural covariance/mean moment matching (`moment_match`) along the r-D Lie manifold (zero decoder bias!)
     (b) Confidence-filtered CTC self-training (`pseudo_ctc`)
     (c) Combined `moment_match -> pseudo_ctc`
     vs hold c_15, random r=8, and unconstrained full SO(256).

Usage:
    ~/envs/bit-mac/bin/python scripts/shared_lie_manifold.py \
        --m0-ckpt results/mechinterp/phase2/longitudinal_traversal/m0_ckpt.pt \
        --ranks 4 8 --epochs 25 --device mps \
        --out results/mechinterp/phase2/shared_lie_manifold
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

        # Small random symmetry-breaking init for shared generators (zero coords -> exact identity at step 0!)
        self.gen_skew_raw = nn.Parameter(torch.randn(rank, dim, dim) * 2e-3)
        self.gen_shift = nn.Parameter(torch.randn(rank, dim) * 2e-3)
        self.gen_scale = nn.Parameter(torch.randn(rank, dim) * 2e-3)

        # Per-day low-dimensional drift coordinates c_d in R^r (initialized at 0 -> exact identity at step 0)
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
        sk_u, sh_u, sc_u = self.day_params(uniq)
        if sk_u.device.type == "mps":
            rots_u = torch.matrix_exp(sk_u.cpu()).to(sk_u.device)
        else:
            rots_u = torch.matrix_exp(sk_u)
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
        shifts = b_sh[None] + np.einsum("dr,rd->dd", c, B_s) if False else (b_sh[None] + c @ B_s)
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


# ---------------------------------------------------------------- Fitting the shared manifold on past days

def fit_shared_lie_manifold(
    label: str,
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    past_train_rows: list[dict],
    val_by_day: dict[int, list[dict]],
    num_past_days: int,
    rank: int,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict]:
    """End-to-end training of SharedLieDriftManifold strictly on past days 0..num_past_days-1."""
    t0 = time.time()
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    torch.manual_seed(seed + rank)
    manifold = SharedLieDriftManifold(
        num_days=num_past_days, dim=256, rank=rank, l2_gen=5e-4, l2_coord=1e-3, lambda_smooth=1e-2
    ).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, manifold)

    # Higher LR on scalar coordinates c_d than on 256x256 generators so coordinates spread quickly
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
    past_val_all = [r for d in range(num_past_days) for r in val_by_day[d]]

    try:
        for ep in range(1, epochs + 1):
            manifold.train()
            order = list(range(len(past_train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_rows = [past_train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(batch_rows, tok, dataset_idx, device)
                with manifold.using(b["day_idx"]):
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
                        with manifold.using(b["day_idx"]):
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
        "best_epoch": best_ep,
        "best_past_val_cer": round(best_cer, 4),
        "mean_skew_fro": round(float(np.mean([np.linalg.norm(s, "fro") for s in best_export["skews"]])), 3),
        "seconds": round(time.time() - t0, 1),
    }
    return best_export, info


# ---------------------------------------------------------------- Future-day coordinate optimization & Unsupervised Moment Matching

def fit_future_subspace_ceiling(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    day_train_rows: list[dict],
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize ONLY the r scalar coordinates of `adapter_mod` on full future-day train split (true subspace ceiling)."""
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter_mod = adapter_mod.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter_mod)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)
    rng = random.Random(42)

    try:
        adapter_mod.train()
        for _ in range(epochs):
            order = list(range(len(day_train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                chunk = [day_train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(chunk, tok, dataset_idx, device)
                d0 = torch.zeros_like(b["day_idx"])
                with adapter_mod.using(d0):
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
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth

    return adapter_mod.export_numpy()


@torch.no_grad()
def compute_reference_moments(
    frozen_ndt: nn.Module,
    ref_rows: list[dict],
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    skews: np.ndarray | None = None,
    shifts: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reference mean (D,) and covariance (D, D) of manifold-adapted spikes on anchor days."""
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    rots = None
    if skews is not None:
        rots = torch.from_numpy(np.stack([lgd.so_exp(s) for s in skews], axis=0)).float().to(device)
        sh_t = torch.from_numpy(shifts).float().to(device)
        sc_t = torch.from_numpy(scales).float().clamp(-2.0, 2.0).exp().to(device)
    xs = []
    for i in range(0, len(ref_rows), batch_size):
        b = s1.collate_ctc(ref_rows[i : i + batch_size], tok, dataset_idx, device)
        sp = b["spikes"]
        sm = orig_smooth(sp).float()
        if rots is not None:
            d_idx = b["day_idx"]
            sm = sc_t.index_select(0, d_idx).unsqueeze(1) * torch.bmm(sm - sh_t.index_select(0, d_idx).unsqueeze(1), rots.index_select(0, d_idx))
        valid = ~(sp == -100.0).all(dim=-1)
        xs.append(sm[valid].cpu())
    X = torch.cat(xs, dim=0)
    mu = X.mean(dim=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, X.shape[0] - 1)
    return mu, cov


def run_unsupervised_moment_match(
    frozen_ndt: nn.Module,
    unlabeled_rows: list[dict],
    ref_mu: torch.Tensor,
    ref_cov: torch.Tensor,
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    steps: int = 60,
    lr: float = 0.08,
    batch_size: int = 64,
    is_full_ortho: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZERO-LABEL neural covariance + mean alignment along `adapter_mod` (zero decoder bias, zero blank collapse!)."""
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    # Pre-extract smoothed valid neural bins once (runs in <1s and makes 60 optimization steps instantaneous!)
    xs = []
    with torch.no_grad():
        for i in range(0, len(unlabeled_rows), batch_size):
            b = s1.collate_ctc(unlabeled_rows[i : i + batch_size], tok, dataset_idx, device)
            sp = b["spikes"]
            sm = orig_smooth(sp)
            valid = ~(sp == -100.0).all(dim=-1)
            xs.append(sm[valid].float())
    X = torch.cat(xs, dim=0)  # (N_bins, 256) on device
    mu_x = X.mean(dim=0)
    Xc = X - mu_x
    cov_x = (Xc.T @ Xc) / max(1, X.shape[0] - 1)

    ref_mu_d = ref_mu.to(device)
    ref_cov_d = ref_cov.to(device)
    cov_norm = (ref_cov_d ** 2).mean().clamp_min(1e-6)
    mu_norm = (ref_mu_d ** 2).mean().clamp_min(1e-6)

    adapter_mod = adapter_mod.to(device)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)

    adapter_mod.train()
    for _ in range(steps):
        if is_full_ortho:
            raw = adapter_mod.skew_raw[0].float()
            skew = raw - raw.T
            sh = adapter_mod.shift[0].float()
            sc = adapter_mod.log_scale[0].float()
        else:
            skew, sh, sc = adapter_mod.current_params()
        rot = torch.matrix_exp(skew.cpu()).to(device) if skew.device.type == "mps" else torch.matrix_exp(skew)
        scale = sc.clamp(-2.0, 2.0).exp()

        # Exact closed-form transformed mean & covariance: y = scale * ((x - sh) @ rot)
        A = rot * scale.unsqueeze(0)  # (D, D): y = (x - sh) @ A
        mu_y = (mu_x - sh) @ A
        cov_y = A.T @ cov_x @ A

        loss_mu = ((mu_y - ref_mu_d) ** 2).mean() / mu_norm
        loss_cov = ((cov_y - ref_cov_d) ** 2).mean() / cov_norm
        loss = loss_cov + loss_mu + adapter_mod.reg_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_mod.parameters(), 2.0)
        opt.step()

    if is_full_ortho:
        raw = adapter_mod.skew_raw[0].detach().float().cpu().numpy()
        return (
            (raw - raw.T).astype(np.float64),
            adapter_mod.shift[0].detach().float().cpu().numpy().astype(np.float64),
            adapter_mod.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
        )
    return adapter_mod.export_numpy()


# ---------------------------------------------------------------- Main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/t12_b2t24_cache.h5")
    ap.add_argument("--init", type=Path, default=ROOT / "checkpoints/ssl_human/BEST_core")
    ap.add_argument("--m0-ckpt", type=Path, default=ROOT / "results/mechinterp/phase2/longitudinal_traversal/m0_ckpt.pt")
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--epochs", type=int, default=25, help="Epochs to fit shared Lie manifold on past days 0..15")
    ap.add_argument("--ceiling-epochs", type=int, default=15, help="Epochs to fit future-day scalar coordinates for subspace ceiling")
    ap.add_argument("--fewshot-steps", type=int, default=25)
    ap.add_argument("--unsup-steps", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--base-days", type=int, default=6)
    ap.add_argument("--past-days", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=ROOT / "results/mechinterp/phase2/shared_lie_manifold")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    m0_ckpt = args.m0_ckpt.resolve()
    init_dir = args.init.resolve()
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = load_cache(args.cache)
    ds.pop("test", None)  # BIT-test strictly locked

    train_by_day: dict[int, list[dict]] = {}
    val_by_day: dict[int, list[dict]] = {}
    day_ordinals: dict[int, int] = {}
    for r in ds["train"]:
        d = int(r["day_idx"])
        train_by_day.setdefault(d, []).append(r)
        day_ordinals[d] = lgd.parse_day_ordinal(r["day"])
    for r in ds["val"]:
        val_by_day.setdefault(int(r["day_idx"]), []).append(r)

    all_days = sorted(train_by_day)
    num_days = len(all_days)
    ordinals = np.array([day_ordinals[d] for d in all_days], dtype=np.float64)
    dates = [dt.date.fromordinal(int(o)).isoformat() for o in ordinals]

    base_days = list(range(args.base_days))
    past_days = list(range(args.past_days))
    future_days = list(range(args.past_days, num_days))
    anchor_day = args.past_days - 1

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX["willett_2023_text"])

    say(f"Loading cached M0 from {m0_ckpt}")
    assert m0_ckpt.exists(), f"Missing cached M0 checkpoint: {m0_ckpt}"
    m0_ndt, m0_head = lgd.build_ctc_model(init_dir, tok, device, seed=args.seed)
    ck = torch.load(m0_ckpt, map_location=device, weights_only=False)
    m0_ndt.encoder.load_state_dict(ck["encoder"])
    m0_head.load_state_dict(ck["head"])
    ldt._freeze_model(m0_ndt, m0_head)

    base_tr_rows = [r for d in base_days for r in train_by_day[d]]

    zeros_sk = np.zeros((256, 256), dtype=np.float64)
    zeros_v = np.zeros(256, dtype=np.float64)
    raw_future = ldt.eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in future_days}, future_days, tok, dataset_idx, device
    )
    say(f"Future baseline (d{future_days[0]}..{future_days[-1]}): raw M0 CER={raw_future['cer']*100:.2f}%")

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
                rank, tok, dataset_idx, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            )
            np.savez_compressed(cache_npz, **exp, info_json=json.dumps(fit_info))

        # Anchor state = last past day (d=15) on the clean manifold!
        sk15, sh15, sc15 = exp["skews"][anchor_day], exp["shifts"][anchor_day], exp["scales"][anchor_day]
        B_r, B_s, B_c = exp["B_rot"], exp["B_sh"], exp["B_sc"]
        B_rand = make_random_generators_like(exp, seed=700 + rank)

        hold_fut = ldt.eval_day_dict(
            m0_ndt, m0_head, val_by_day, {d: (sk15, sh15, sc15) for d in future_days}, future_days, tok, dataset_idx, device
        )
        say(f"[r={rank}] Clean hold_c15 on future d{future_days[0]}..{future_days[-1]}: CER={hold_fut['cer']*100:.2f}% WER={hold_fut['wer']*100:.2f}% "
            f"(mean past ||log Q||_F={fit_info['mean_skew_fro']:.2f})")

        # --- Test 1: True Subspace Ceiling on unseen future days (coupled r params, decoupled 3r params, random r params) ---
        ceil_coupled, ceil_decoupled, ceil_random = {}, {}, {}
        for d in future_days:
            ad_c = ldt.SubspaceDriftAdapter(sk15, sh15, sc15, B_r, B_s, B_c, decoupled=False, l2_trust=1e-3)
            ceil_coupled[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_c, tok, dataset_idx, device, epochs=args.ceiling_epochs, lr=0.08
            )
            ad_d = ldt.SubspaceDriftAdapter(sk15, sh15, sc15, B_r, B_s, B_c, decoupled=True, l2_trust=1e-3)
            ceil_decoupled[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_d, tok, dataset_idx, device, epochs=args.ceiling_epochs, lr=0.08
            )
            ad_rnd = ldt.SubspaceDriftAdapter(sk15, sh15, sc15, *B_rand, decoupled=False, l2_trust=1e-3)
            ceil_random[d] = fit_future_subspace_ceiling(
                m0_ndt, m0_head, train_by_day[d], ad_rnd, tok, dataset_idx, device, epochs=args.ceiling_epochs, lr=0.08
            )
        r_ceil_c = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_coupled, future_days, tok, dataset_idx, device)
        r_ceil_d = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_decoupled, future_days, tok, dataset_idx, device)
        r_ceil_rnd = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ceil_random, future_days, tok, dataset_idx, device)
        say(f"[r={rank} CEILING on unseen future] coupled ({rank}p) CER={r_ceil_c['cer']*100:.2f}% | "
            f"decoupled ({3*rank}p) CER={r_ceil_d['cer']*100:.2f}% | random ({rank}p) CER={r_ceil_rnd['cer']*100:.2f}% "
            f"| hold_c15={hold_fut['cer']*100:.2f}%")

        # --- Test 2: Noise-Free Drift Physics on clean 24-day manifold trajectory (past 0..15 + coupled ceiling 16..23) ---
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
        step_w = [lgd.so_log(clean_Qs[d].T @ clean_Qs[d + 1]) for d in range(num_days - 1)]
        lag1 = [lgd.lie_cosine(step_w[i], step_w[i + 1]) for i in range(len(step_w) - 1)]
        dist_d0 = [round(ldt.so_geodesic_dist(clean_Qs[0], clean_Qs[d]), 3) for d in all_days]
        msd_bins = []
        for lo, hi in [(1, 10), (10, 20), (20, 35), (35, 55), (55, 80), (80, 125)]:
            m = (p_dt_a >= lo) & (p_dt_a < hi)
            if m.any():
                msd_bins.append({
                    "lag_range": f"{lo}-{hi}d",
                    "mean_dt": round(float(p_dt_a[m].mean()), 1),
                    "mean_geo_dist": round(float(np.sqrt(p_g2_a[m]).mean()), 3),
                    "mean_geo_msd": round(float(p_g2_a[m].mean()), 2),
                })
        say(f"[r={rank} CLEAN PHYSICS] beta_geo={beta_g:.2f}, beta_shift={beta_s:.2f}, beta_scale={beta_c:.2f} | "
            f"lag1_cos={np.mean(lag1):+.3f} | dist(d0->d1)={dist_d0[1]:.2f} -> dist(d0->d23)={dist_d0[-1]:.2f}")

        # --- Test 3: Few-Shot Supervised Traversal (calibrated lr + strong trust region so N=1 never overshoots!) ---
        fewshot = {}
        methods = [
            (f"coupled_r{rank}", lambda: ldt.SubspaceDriftAdapter(sk15, sh15, sc15, B_r, B_s, B_c, decoupled=False, l2_trust=5e-2), 0.05, False),
            (f"decoupled_r{rank}", lambda: ldt.SubspaceDriftAdapter(sk15, sh15, sc15, B_r, B_s, B_c, decoupled=True, l2_trust=5e-2), 0.05, False),
            (f"random_r{rank}", lambda: ldt.SubspaceDriftAdapter(sk15, sh15, sc15, *B_rand, decoupled=False, l2_trust=5e-2), 0.05, False),
            ("full_so256", lambda: ldt._make_full_ortho_init(sk15, sh15, sc15, l2_trust=5e-2), 0.002, True),
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            skey = f"N={n_shots}"
            fewshot[skey] = {}
            supports = {}
            for d in future_days:
                rng_d = random.Random(args.seed + 2000 * d + n_shots)
                supports[d] = rng_d.sample(train_by_day[d], min(n_shots, len(train_by_day[d])))
            for mname, factory, lr_m, is_full in methods:
                adapted = {}
                for d in future_days:
                    adapted[d] = ldt.run_fewshot_traversal(
                        m0_ndt, m0_head, supports[d], factory(), tok, dataset_idx, device,
                        steps=args.fewshot_steps, lr=lr_m, is_full_ortho=is_full,
                    )
                res = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, adapted, future_days, tok, dataset_idx, device)
                fewshot[skey][mname] = {"cer": res["cer"], "wer": res["wer"]}
            say(f"[r={rank} Few-shot {skey:4s}] hold={hold_fut['cer']*100:.2f}% | "
                f"coupled={fewshot[skey][f'coupled_r{rank}']['cer']*100:.2f}% | "
                f"decoupled={fewshot[skey][f'decoupled_r{rank}']['cer']*100:.2f}% | "
                f"random={fewshot[skey][f'random_r{rank}']['cer']*100:.2f}% | "
                f"full={fewshot[skey]['full_so256']['cer']*100:.2f}%")

        # --- Test 4: Zero-Label Unsupervised Traversal (moment_match, pseudo_ctc, moment_match -> pseudo_ctc) ---
        # Compute reference moments on manifold-adapted past days (anchor d15 + base days) so step 0 is calibrated!
        ref_mu, ref_cov = compute_reference_moments(
            m0_ndt, base_tr_rows, tok, dataset_idx, device,
            skews=exp["skews"], shifts=exp["shifts"], scales=exp["scales"],
        )
        unsup = {}
        u_specs = [
            (f"coupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=False, l2_trust=5e-2), 0.02, 0.04, False),
            (f"decoupled_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, B_r, B_s, B_c, decoupled=True, l2_trust=5e-2), 0.02, 0.04, False),
            (f"random_r{rank}", lambda sk, sh, sc: ldt.SubspaceDriftAdapter(sk, sh, sc, *B_rand, decoupled=False, l2_trust=5e-2), 0.02, 0.04, False),
            ("full_so256", lambda sk, sh, sc: ldt._make_full_ortho_init(sk, sh, sc, l2_trust=5e-2), 0.001, 0.0015, True),
        ]
        for mname, factory, lr_mm, lr_ps, is_full in u_specs:
            mm_ad, ps_ad, comb_ad = {}, {}, {}
            for d in future_days:
                unlabeled = [{"spikes": r["spikes"], "sentence": "", "day_idx": 0} for r in train_by_day[d]]
                mm_ad[d] = run_unsupervised_moment_match(
                    m0_ndt, unlabeled, ref_mu, ref_cov, factory(sk15, sh15, sc15), tok, dataset_idx, device,
                    steps=30, lr=lr_mm, is_full_ortho=is_full,
                )
                ps_ad[d] = ldt.run_unsupervised_pseudo_ctc(
                    m0_ndt, m0_head, unlabeled, factory(sk15, sh15, sc15), tok, dataset_idx, device,
                    rounds=2, steps_per_round=max(1, args.unsup_steps // 2), lr=lr_ps, is_full_ortho=is_full,
                )
                # Combined: initialize at moment-matched point, then refine with confidence-filtered pseudo-CTC
                sk_m, sh_m, sc_m = mm_ad[d]
                comb_ad[d] = ldt.run_unsupervised_pseudo_ctc(
                    m0_ndt, m0_head, unlabeled, factory(sk_m, sh_m, sc_m), tok, dataset_idx, device,
                    rounds=2, steps_per_round=max(1, args.unsup_steps // 2), lr=lr_ps, is_full_ortho=is_full,
                )
            for tag, ad_d in [("moment_match", mm_ad), ("pseudo_ctc", ps_ad), ("mm+pseudo_ctc", comb_ad)]:
                r_u = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, ad_d, future_days, tok, dataset_idx, device)
                unsup[f"{tag} · {mname}"] = {"cer": r_u["cer"], "wer": r_u["wer"]}
            say(f"[r={rank} Zero-label {mname:13s}] mm={unsup[f'moment_match · {mname}']['cer']*100:.2f}% | "
                f"pseudo={unsup[f'pseudo_ctc · {mname}']['cer']*100:.2f}% | "
                f"mm+pseudo={unsup[f'mm+pseudo_ctc · {mname}']['cer']*100:.2f}% (hold={hold_fut['cer']*100:.2f}%)")

        results_by_rank[f"r={rank}"] = {
            "fit_info": fit_info,
            "hold_c15_future": hold_fut,
            "ceiling": {
                "coupled": {"cer": r_ceil_c["cer"], "wer": r_ceil_c["wer"]},
                "decoupled": {"cer": r_ceil_d["cer"], "wer": r_ceil_d["wer"]},
                "random": {"cer": r_ceil_rnd["cer"], "wer": r_ceil_rnd["wer"]},
            },
            "clean_physics": {
                "beta_geo": round(float(beta_g), 4),
                "beta_shift": round(float(beta_s), 4),
                "beta_scale": round(float(beta_c), 4),
                "lag1_cos_mean": round(float(np.mean(lag1)), 4),
                "dist_from_d0": dist_d0,
                "msd_bins": msd_bins,
            },
            "fewshot": fewshot,
            "zero_label": unsup,
        }

    summary = {
        "device": str(device),
        "seed": args.seed,
        "ranks": args.ranks,
        "raw_future": raw_future,
        "results": results_by_rank,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write markdown report
    lines = [
        "# End-to-End Shared Low-Rank Lie-Algebra Drift Manifold on SO(256) (T12)",
        "",
        f"- **Strictly causal split:** Past days `0..{anchor_day}` learn shared Lie generators $\\{{B_1,\\dots,B_r\\}}$; unseen future days `{future_days[0]}..{future_days[-1]}` (142 val trials) traverse ONLY the $r$ scalar coordinates starting from $c_{{{anchor_day}}}$.",
        f"- **Raw unadapted M0 on unseen future days:** CER `{raw_future['cer']*100:.2f}%` (WER `{raw_future['wer']*100:.2f}%`).",
        "",
    ]
    for rk, d in results_by_rank.items():
        r = d["fit_info"]["rank"]
        h = d["hold_c15_future"]["cer"]
        c = d["ceiling"]
        p = d["clean_physics"]
        lines += [
            f"## Rank `{rk}` (`{r}` coupled scalars/day vs `33,152` full SO(256))",
            "",
            f"- **Past val CER (days 0..15):** `{d['fit_info']['best_past_val_cer']*100:.2f}%` | Mean `||log Q||_F = {d['fit_info']['mean_skew_fro']:.2f}` (down from `~25` noisy independent fit!)",
            f"- **Clean Physics (24d):** $\\beta_{{\\text{{geo}}}} = {p['beta_geo']:.2f}$, $\\beta_{{\\text{{shift}}}} = {p['beta_shift']:.2f}$, $\\beta_{{\\text{{scale}}}} = {p['beta_scale']:.2f}$ | lag-1 cos `{p['lag1_cos_mean']:+.3f}` | `d(0->1) = {p['dist_from_d0'][1]:.2f}` → `d(0->23) = {p['dist_from_d0'][-1]:.2f}`",
            f"- **Unseen Future Subspace Ceiling (`d16..23`):** Hold `c15` = `{h*100:.2f}%` | **Coupled ({r}p) = `{c['coupled']['cer']*100:.2f}%`** | **Decoupled ({3*r}p) = `{c['decoupled']['cer']*100:.2f}%`** | Random ({r}p) = `{c['random']['cer']*100:.2f}%`",
            "",
            "### Few-Shot Supervised Traversal (`d16..23`, start = `c15`)",
            "",
            f"| Shots $N$/day | Coupled ({r}p) | Decoupled ({3*r}p) | Random ({r}p) | Full SO(256) (33k p) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            row = d["fewshot"][f"N={n_shots}"]
            lines.append(
                f"| {n_shots} | **{row[f'coupled_r{r}']['cer']*100:.2f}%** | **{row[f'decoupled_r{r}']['cer']*100:.2f}%** | "
                f"{row[f'random_r{r}']['cer']*100:.2f}% | {row['full_so256']['cer']*100:.2f}% |"
            )
        lines += [
            "",
            "### Zero-Label Unsupervised Traversal (`d16..23`, start = `c15`)",
            "",
            "| Method | Future Val CER | Future Val WER | Delta vs Hold `c15` |",
            "|---|---:|---:|---:|",
            f"| hold_c15 (0 steps) | {h*100:.2f}% | {d['hold_c15_future']['wer']*100:.2f}% | +0.00 pp |",
        ]
        for k_u, v_u in d["zero_label"].items():
            lines.append(f"| {k_u} | {v_u['cer']*100:.2f}% | {v_u['wer']*100:.2f}% | {(v_u['cer']-h)*100:+.2f} pp |")
        lines.append("")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

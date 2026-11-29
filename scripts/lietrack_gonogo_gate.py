#!/usr/bin/env python
"""Decisive Go/No-Go Gate for Chrono-Lie Manifold / LieTrack (Fable + Astra Audit Edition).

Resolves every blocker and scientific control identified in adversarial code & science review:
  1. Trains a MATCHED Low-Rank Affine Subspace (W_0 + sum_j c_j A_j, NO orthogonality/exp) on the
     exact same T15 past 30 days (d0..29) as `manifold_r8.npz` (cached to `affine_manifold_r8.npz`).
  2. Fixes all numerical & fairness bugs:
     - Sum-reduced Frobenius L2 (`0.5 * lam * ||res||_F^2`) applied IDENTICALLY across all adapters
       (and logs per-day `||res||_F` and `||c·B||_F` to prove the trust region is active).
     - Adapter forward runs under `autocast(enabled=False)` (pure fp32) for identical precision.
     - Independent `RollingAffineAdapter` carrying `(A, b)` day-to-day (zero sharing with `Full SO`).
     - Pinned, Gram-Schmidt orthogonalized basis folding (`B[:r0]` NEVER evicted!).
     - Strict within-day causal block filtering (calibration shots drawn ONLY from blocks strictly
       preceding the day's first validation block whenever earlier blocks exist; logged per day).
     - Multi-seed paired support draws (3 seeds) + 1,000-resample paired trial-level bootstrap 95% CIs.
     - Per-trial predictions saved and JSON checkpointed incrementally after each method.
  3. Head-to-head Go/No-Go Matrix at N in {5, 20} (plus Fixed-Subspace Full Ceiling):
     - Subspace-only (zero residual): `Fixed Lie SO(512) r=8` vs `Fixed Affine Subspace r=8` vs `Random Lie r=8`
     - Hybrid & ablations:
         `LieTrack (No-Fold)` vs `LieTrack (Pinned-Fold)` vs `Matched AffineTrack (No-Fold)`
         vs `Residual-Only SO(512)` vs `Random-Basis+Residual SO(512)` vs `Independent Rolling B2T Affine`
  4. Wire-Preserving Causal Array-Boundary Control (3 wire-paired shuffle seeds keeping all 256/256
     same-wire TX<->SBP pairs intact + `same_wire_only_256x_so2` + `anatomical_4x_so128` + `full_so512`).
  5. Bug-fixed Open-Vocab `Qwen/Qwen2.5-0.5B` Clinical LM-Beam WER (fixed space CTC mass, split-half
     past-val tuning, reporting `greedy_cer`, vocab-consistent `ctc_wer` [no 7.2% apostrophe floor], and `raw_wer`).

Provenance note (logged in report): `BEST_core` SSL pretraining saw unlabeled neural spikes across all
45 sessions (`configs/ssl_human.yaml`), while supervised speech head `M0` only saw `d0..9` labels and
the manifolds only saw `d0..29` labels. Unseen future days `d30..44` are strictly label-unseen (not signal-unseen).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))
sys.path.insert(0, str(ROOT / "scripts"))

import lietrack_clinical_and_anatomy as lca  # noqa: E402
import lietrack_t15_bench as ltb  # noqa: E402
import longitudinal_drift_traversal as ldt  # noqa: E402
import longitudinal_geodesic_drift as lgd  # noqa: E402
import shared_lie_manifold as slm  # noqa: E402
import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import ctc_lm_decoder, day_adapter, subword_ctc  # noqa: E402


def say(msg: str) -> None:
    print(f"[gonogo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Matched Low-Rank Affine Subspace (Past Training)

class SharedAffineManifold(nn.Module):
    """Exact non-orthogonal counterpart to `SharedLieManifold`:
         W_d = I + sum_{j=1}^r c_{d,j} A_j    (unconstrained A_j in R^{D x D}, NO skew, NO matrix_exp)
         y   = exp(sc_d) * ((x - sh_d) @ W_d)
    """

    def __init__(self, num_days: int, dim: int, rank: int):
        super().__init__()
        self.num_days = int(num_days)
        self.dim = int(dim)
        self.rank = int(rank)
        self.A_basis = nn.Parameter(torch.randn(rank, dim, dim) * 1e-3)
        self.B_sh = nn.Parameter(torch.zeros(rank, dim))
        self.B_sc = nn.Parameter(torch.zeros(rank, dim))
        self.coords = nn.Parameter(torch.zeros(num_days, rank))
        self._active_day: torch.Tensor | None = None

    @contextlib.contextmanager
    def using(self, day_idx: torch.Tensor):
        prev = self._active_day
        self._active_day = day_idx
        try:
            yield
        finally:
            self._active_day = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._active_day is None:
            raise RuntimeError("SharedAffineManifold called outside using(day_idx)")
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            d_idx = self._active_day.to(x.device).long()
            out = torch.empty_like(xf)
            eye = torch.eye(self.dim, device=x.device, dtype=torch.float32)
            for d_val in d_idx.unique().tolist():
                mask = d_idx == int(d_val)
                c = self.coords[int(d_val)]
                W = eye + torch.einsum("k,kij->ij", c, self.A_basis)
                sh = torch.einsum("k,kd->d", c, self.B_sh)
                sc = torch.einsum("k,kd->d", c, self.B_sc).clamp(-2.0, 2.0).exp()
                out[mask] = sc.view(1, 1, -1) * torch.matmul(xf[mask] - sh.view(1, 1, -1), W)
        return out.to(orig_dtype)

    @torch.no_grad()
    def export_numpy(self) -> dict[str, np.ndarray]:
        A_b = self.A_basis.detach().float().cpu().numpy().astype(np.float64)
        B_s = self.B_sh.detach().float().cpu().numpy().astype(np.float64)
        B_c = self.B_sc.detach().float().cpu().numpy().astype(np.float64)
        C = self.coords.detach().float().cpu().numpy().astype(np.float64)
        eye = np.eye(self.dim, dtype=np.float64)
        Ws = eye[None] + np.einsum("dk,kij->dij", C, A_b)
        shs = np.einsum("dk,kd->dd", C, B_s) if False else np.einsum("dk,kj->dj", C, B_s)
        scs = np.einsum("dk,kj->dj", C, B_c)
        return {"A_basis": A_b, "B_sh": B_s, "B_sc": B_c, "coords": C, "Ws": Ws, "shifts": shs, "scales": scs}


def train_matched_affine_manifold(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    past_train: list[dict],
    past_val: list[dict],
    num_past_days: int,
    dim: int,
    rank: int,
    tok: subword_ctc.CharTokenizer,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 35,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], float]:
    """Train SharedAffineManifold on the exact same past days & hyperparameters as SharedLieManifold."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    manifold = SharedAffineManifold(num_past_days, dim, rank).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, manifold)
    opt = torch.optim.AdamW(manifold.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    rng = random.Random(seed)

    best_cer = 1.0
    best_exp = manifold.export_numpy()
    try:
        for ep in range(1, epochs + 1):
            manifold.train()
            order = list(past_train)
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                b = s1.collate_ctc(order[i : i + batch_size], tok, dataset_idx, device)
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
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(manifold.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep in (1, 10, 20, epochs) or ep % 5 == 0:
                manifold.eval()
                hyps, refs = [], []
                for i in range(0, len(past_val), 32):
                    b = s1.collate_ctc(past_val[i : i + 32], tok, dataset_idx, device)
                    with torch.no_grad(), manifold.using(b["day_idx"]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        h, m, *_ = frozen_ndt.encoder(
                            b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                        )
                        lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                    hyps.extend(subword_ctc.greedy_ctc_decode(lp, m.sum(dim=1).to(torch.long), tok))
                    refs.extend(b["sentences"])
                cer = subword_ctc.score_ctc_predictions(refs, hyps)["cer"]
                if cer < best_cer:
                    best_cer = cer
                    best_exp = manifold.export_numpy()
                say(f"[AffineManifold r={rank} ep {ep:02d}/{epochs}] past_val CER={cer*100:.2f}% (best {best_cer*100:.2f}%)")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
    return best_exp, best_cer


# ---------------------------------------------------------------- Bug-Fixed Adapters (Sum-L2, FP32 Forward, Pinned Folding)

class CleanLieAdapter(nn.Module):
    """FP32-forward SO(D) adapter with sum-reduced Frobenius penalty:
         Omega = skew0 + sum_j c_j B_j + (res - res^T)
    Supports:
      - Fixed Lie subspace (`use_residual=False`, `r > 0`)
      - LieTrack hybrid (`use_residual=True`, `r > 0`)
      - Residual-Only SO(D) (`use_residual=True`, `r = 0`)
    """

    def __init__(
        self,
        skew0: np.ndarray,
        shift0: np.ndarray,
        scale0: np.ndarray,
        B_rot: np.ndarray,
        B_sh: np.ndarray,
        B_sc: np.ndarray,
        *,
        l2_coord: float = 1e-2,
        l2_res_sum: float = 1e-2,
        use_residual: bool = True,
    ):
        super().__init__()
        self.dim = skew0.shape[0]
        self.rank = B_rot.shape[0]
        self.l2_coord = float(l2_coord)
        self.l2_res_sum = float(l2_res_sum)
        self.use_residual = bool(use_residual)

        self.register_buffer("skew0", torch.from_numpy(skew0).float())
        self.register_buffer("shift0", torch.from_numpy(shift0).float())
        self.register_buffer("scale0", torch.from_numpy(scale0).float())
        self.register_buffer("B_rot", torch.from_numpy(B_rot).float())
        self.register_buffer("B_sh", torch.from_numpy(B_sh).float())
        self.register_buffer("B_sc", torch.from_numpy(B_sc).float())

        self.c = nn.Parameter(torch.zeros(self.rank)) if self.rank > 0 else None
        if self.use_residual:
            self.res_skew_raw = nn.Parameter(torch.zeros(self.dim, self.dim))
            self.res_shift = nn.Parameter(torch.zeros(self.dim))
            self.res_scale = nn.Parameter(torch.zeros(self.dim))
        else:
            self.res_skew_raw = None
            self.res_shift = None
            self.res_scale = None

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def current_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sk = self.skew0
        sh = self.shift0
        sc = self.scale0
        if self.c is not None and self.rank > 0:
            sk = sk + torch.einsum("k,kij->ij", self.c, self.B_rot)
            sh = sh + torch.einsum("k,kd->d", self.c, self.B_sh)
            sc = sc + torch.einsum("k,kd->d", self.c, self.B_sc)
        if self.use_residual and self.res_skew_raw is not None:
            sk = sk + (self.res_skew_raw - self.res_skew_raw.T)
            sh = sh + self.res_shift
            sc = sc + self.res_scale
        sk = 0.5 * (sk - sk.T)
        return sk, sh, sc

    def reg_loss(self) -> torch.Tensor:
        loss = torch.zeros((), device=self.skew0.device, dtype=torch.float32)
        if self.c is not None and self.rank > 0:
            loss = loss + 0.5 * self.l2_coord * (self.c ** 2).sum()
        if self.use_residual and self.res_skew_raw is not None:
            rsk = self.res_skew_raw - self.res_skew_raw.T
            # Sum-reduced Frobenius penalty: 0.5 * lam * (0.5*||rsk||_F^2 + ||rsh||_2^2 + ||rsc||_2^2)
            # (0.5 on rsk accounts for symmetric double counting of upper+lower triangle)
            loss = loss + 0.5 * self.l2_res_sum * (
                0.5 * (rsk ** 2).sum() + (self.res_shift ** 2).sum() + (self.res_scale ** 2).sum()
            )
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            sk, sh, sc = self.current_params()
            rot = torch.matrix_exp(sk.cpu()).to(sk.device) if sk.device.type == "mps" else torch.matrix_exp(sk)
            scale = sc.clamp(-2.0, 2.0).exp()
            yv = scale.view(1, 1, -1) * torch.matmul(x.float() - sh.view(1, 1, -1), rot)
        return yv.to(orig_dtype)

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        basis_fro = 0.0
        if self.c is not None and self.rank > 0:
            basis_fro = float(torch.linalg.norm(torch.einsum("k,kij->ij", self.c, self.B_rot)).item())
        res_fro = 0.0
        if self.use_residual and self.res_skew_raw is not None:
            res_fro = float(torch.linalg.norm(self.res_skew_raw - self.res_skew_raw.T).item())
        return {"basis_fro": round(basis_fro, 3), "res_fro": round(res_fro, 3)}

    @torch.no_grad()
    def export_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sk, sh, sc = self.current_params()
        return sk.cpu().numpy().astype(np.float64), sh.cpu().numpy().astype(np.float64), sc.cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def export_residual_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self.use_residual or self.res_skew_raw is None:
            return None
        rsk = (self.res_skew_raw - self.res_skew_raw.T).cpu().numpy().astype(np.float64)
        return rsk, self.res_shift.cpu().numpy().astype(np.float64), self.res_scale.cpu().numpy().astype(np.float64)


class CleanAffineSubspaceAdapter(nn.Module):
    """Exact non-orthogonal counterpart to `CleanLieAdapter`:
         W = W0 + sum_j c_j A_j + res_W
         y = exp(sc) * ((x - sh) @ W)
    Uses the EXACT same sum-reduced Frobenius penalty (`0.5 * l2_res_sum * (||res_W||_F^2 + ...)`).
    """

    def __init__(
        self,
        W0: np.ndarray,
        shift0: np.ndarray,
        scale0: np.ndarray,
        A_basis: np.ndarray,
        B_sh: np.ndarray,
        B_sc: np.ndarray,
        *,
        l2_coord: float = 1e-2,
        l2_res_sum: float = 1e-2,
        use_residual: bool = True,
    ):
        super().__init__()
        self.dim = W0.shape[0]
        self.rank = A_basis.shape[0]
        self.l2_coord = float(l2_coord)
        self.l2_res_sum = float(l2_res_sum)
        self.use_residual = bool(use_residual)

        self.register_buffer("W0", torch.from_numpy(W0).float())
        self.register_buffer("shift0", torch.from_numpy(shift0).float())
        self.register_buffer("scale0", torch.from_numpy(scale0).float())
        self.register_buffer("A_basis", torch.from_numpy(A_basis).float())
        self.register_buffer("B_sh", torch.from_numpy(B_sh).float())
        self.register_buffer("B_sc", torch.from_numpy(B_sc).float())

        self.c = nn.Parameter(torch.zeros(self.rank)) if self.rank > 0 else None
        if self.use_residual:
            self.res_W = nn.Parameter(torch.zeros(self.dim, self.dim))
            self.res_shift = nn.Parameter(torch.zeros(self.dim))
            self.res_scale = nn.Parameter(torch.zeros(self.dim))
        else:
            self.res_W = None
            self.res_shift = None
            self.res_scale = None

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def current_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        W = self.W0
        sh = self.shift0
        sc = self.scale0
        if self.c is not None and self.rank > 0:
            W = W + torch.einsum("k,kij->ij", self.c, self.A_basis)
            sh = sh + torch.einsum("k,kd->d", self.c, self.B_sh)
            sc = sc + torch.einsum("k,kd->d", self.c, self.B_sc)
        if self.use_residual and self.res_W is not None:
            W = W + self.res_W
            sh = sh + self.res_shift
            sc = sc + self.res_scale
        return W, sh, sc

    def reg_loss(self) -> torch.Tensor:
        loss = torch.zeros((), device=self.W0.device, dtype=torch.float32)
        if self.c is not None and self.rank > 0:
            loss = loss + 0.5 * self.l2_coord * (self.c ** 2).sum()
        if self.use_residual and self.res_W is not None:
            loss = loss + 0.5 * self.l2_res_sum * (
                (self.res_W ** 2).sum() + (self.res_shift ** 2).sum() + (self.res_scale ** 2).sum()
            )
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            W, sh, sc = self.current_params()
            scale = sc.clamp(-2.0, 2.0).exp()
            yv = scale.view(1, 1, -1) * torch.matmul(x.float() - sh.view(1, 1, -1), W)
        return yv.to(orig_dtype)

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        basis_fro = 0.0
        if self.c is not None and self.rank > 0:
            basis_fro = float(torch.linalg.norm(torch.einsum("k,kij->ij", self.c, self.A_basis)).item())
        res_fro = float(torch.linalg.norm(self.res_W).item()) if (self.use_residual and self.res_W is not None) else 0.0
        return {"basis_fro": round(basis_fro, 3), "res_fro": round(res_fro, 3)}

    @torch.no_grad()
    def export_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        W, sh, sc = self.current_params()
        return W.cpu().numpy().astype(np.float64), sh.cpu().numpy().astype(np.float64), sc.cpu().numpy().astype(np.float64)


class RollingAffineAdapter(nn.Module):
    """Independent rolling B2T-style affine adapter carrying `(A, b)` day-to-day (Fable B4 + Astra #2):
         y0 = x @ A + b
         y  = y0 + y0 @ dW + db
    Chained update after day d: A_next = A @ (I + dW), b_next = b @ (I + dW) + db.
    """

    def __init__(self, A0: np.ndarray, b0: np.ndarray, *, l2_res_sum: float = 1e-2):
        super().__init__()
        self.dim = A0.shape[0]
        self.l2_res_sum = float(l2_res_sum)
        self.register_buffer("A0", torch.from_numpy(A0).float())
        self.register_buffer("b0", torch.from_numpy(b0).float())
        self.delta_w = nn.Parameter(torch.zeros(self.dim, self.dim))
        self.delta_b = nn.Parameter(torch.zeros(self.dim))

    @classmethod
    def init_from_so_state(cls, sk0: np.ndarray, sh0: np.ndarray, sc0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rot0 = lgd.so_exp(sk0)
        sc_vec = np.exp(np.clip(sc0, -2.0, 2.0))
        A0 = rot0 * sc_vec[None, :]  # (x - sh0) @ rot0 * sc_vec = x @ A0 + (-sh0 @ A0)
        b0 = -(sh0 @ A0)
        return A0.astype(np.float64), b0.astype(np.float64)

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def reg_loss(self) -> torch.Tensor:
        return 0.5 * self.l2_res_sum * ((self.delta_w ** 2).sum() + (self.delta_b ** 2).sum())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            y0 = torch.matmul(x.float(), self.A0) + self.b0.view(1, 1, -1)
            y = y0 + torch.matmul(y0, self.delta_w) + self.delta_b.view(1, 1, -1)
        return y.to(orig_dtype)

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        return {"basis_fro": 0.0, "res_fro": round(float(torch.linalg.norm(self.delta_w).item()), 3)}

    @torch.no_grad()
    def export_chained_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        A = self.A0.detach().double().cpu().numpy()
        b = self.b0.detach().double().cpu().numpy()
        dW = self.delta_w.detach().double().cpu().numpy()
        db = self.delta_b.detach().double().cpu().numpy()
        eye_plus_dw = np.eye(self.dim, dtype=np.float64) + dW
        return A @ eye_plus_dw, b @ eye_plus_dw + db


def fold_residual_pinned(
    B_r: np.ndarray,
    B_s: np.ndarray,
    B_c: np.ndarray,
    res_r: np.ndarray,
    res_s: np.ndarray,
    res_c: np.ndarray,
    *,
    pinned_rank: int,
    max_tail: int = 8,
    min_rel_norm: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Pinned, Gram-Schmidt orthogonalized basis folding (fixes Fable B3):
    - `B[:pinned_rank]` is NEVER evicted.
    - Projects `res_r` orthogonal to current `B_r` (Frobenius inner product).
    - Appends to the sliding tail `B[pinned_rank : pinned_rank + max_tail]` ONLY if
      `||res_perp||_F >= min_rel_norm * median(||B[:pinned_rank]||_F)`.
    """
    r0 = int(pinned_rank)
    target_norm = float(np.median([np.linalg.norm(B_r[j], "fro") for j in range(r0)]))
    # Gram-Schmidt orthogonalization of res_r against existing B_r
    perp_r = res_r.copy()
    perp_s = res_s.copy()
    perp_c = res_c.copy()
    for j in range(B_r.shape[0]):
        denom = float(np.sum(B_r[j] * B_r[j]))
        if denom > 1e-12:
            proj = float(np.sum(perp_r * B_r[j])) / denom
            perp_r = perp_r - proj * B_r[j]
            perp_s = perp_s - proj * B_s[j]
            perp_c = perp_c - proj * B_c[j]
    perp_r = 0.5 * (perp_r - perp_r.T)
    perp_norm = float(np.linalg.norm(perp_r, "fro"))
    if perp_norm < min_rel_norm * target_norm:
        return B_r, B_s, B_c, False

    scale = target_norm / max(1e-8, perp_norm)
    nr = (perp_r * scale)[None]
    ns = (perp_s * scale)[None]
    nc = (perp_c * scale)[None]

    tail_r = np.concatenate([B_r[r0:], nr], axis=0)[-max_tail:]
    tail_s = np.concatenate([B_s[r0:], ns], axis=0)[-max_tail:]
    tail_c = np.concatenate([B_c[r0:], nc], axis=0)[-max_tail:]
    return (
        np.concatenate([B_r[:r0], tail_r], axis=0),
        np.concatenate([B_s[:r0], tail_s], axis=0),
        np.concatenate([B_c[:r0], tail_c], axis=0),
        True,
    )


def optimize_clean_adapter(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    rows: list[dict],
    adapter: nn.Module,
    tok: subword_ctc.CharTokenizer,
    dataset_idx: int,
    device: torch.device,
    *,
    steps: int = 30,
    lr_coord: float = 0.08,
    lr_res: float = 2e-3,
    batch_size: int = 32,
    seed: int = 42,
) -> nn.Module:
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter = adapter.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)

    pgs = []
    if isinstance(adapter, (CleanLieAdapter, CleanAffineSubspaceAdapter)):
        if adapter.c is not None:
            pgs.append({"params": [adapter.c], "lr": lr_coord, "weight_decay": 0.0})
        if adapter.use_residual:
            res_p = [p for n, p in adapter.named_parameters() if n != "c"]
            if res_p:
                pgs.append({"params": res_p, "lr": lr_res, "weight_decay": 0.1})
    else:
        pgs.append({"params": list(adapter.parameters()), "lr": lr_res, "weight_decay": 0.1})

    opt = torch.optim.AdamW(pgs)
    rng = random.Random(seed)
    try:
        adapter.train()
        for _ in range(steps):
            sample = rows if len(rows) <= batch_size else rng.sample(rows, batch_size)
            b = s1.collate_ctc(sample, tok, dataset_idx, device)
            d0 = torch.zeros_like(b["day_idx"])
            with adapter.using(d0), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
    return adapter


# ---------------------------------------------------------------- Wire-Preserving Causal Masks & Paired Bootstrap

def build_wire_preserving_masks(shuffle_seeds: Sequence[int] = (42, 43, 44)) -> dict[str, np.ndarray]:
    """Build causal masks where shuffled 4xSO(128) keeps all 256/256 physical wires (TX_e, SBP_e) paired!"""
    areas = lca.t15_area_indices()
    full = np.ones((512, 512), dtype=np.float32)
    np.fill_diagonal(full, 0.0)

    # Same-wire-only: 256 disjoint SO(2) blocks linking (e, e+256)
    same_wire_groups = [[e, e + 256] for e in range(256)]

    masks: dict[str, np.ndarray] = {
        "full_so512": full,
        "anatomical_4x_so128": lca.make_block_partition_mask([areas[a]["all"] for a in lca.T15_AREAS], 512),
        "same_wire_256x_so2": lca.make_block_partition_mask(same_wire_groups, 512),
        "shift_scale_only": np.zeros((512, 512), dtype=np.float32),
    }
    for s in shuffle_seeds:
        rng = np.random.default_rng(s)
        wire_perm = rng.permutation(256)
        groups = []
        for g in range(4):
            wires = wire_perm[g * 64 : (g + 1) * 64]
            groups.append(np.concatenate([wires, wires + 256]))
        masks[f"wire_shuffled_4x_so128_s{s}"] = lca.make_block_partition_mask(groups, 512)
    return masks


class CleanMaskedSOAdapter(nn.Module):
    """FP32-forward MaskedSOAdapter with sum-reduced Frobenius penalty."""

    def __init__(self, mask: np.ndarray, l2_sum: float = 1e-4):
        super().__init__()
        self.dim = mask.shape[0]
        self.l2_sum = float(l2_sum)
        self.register_buffer("mask", torch.from_numpy(mask).float())
        self.has_rot = bool(float(mask.sum()) > 0.0)
        self.skew_raw = nn.Parameter(torch.zeros(self.dim, self.dim)) if self.has_rot else None
        self.shift = nn.Parameter(torch.zeros(self.dim))
        self.log_scale = nn.Parameter(torch.zeros(self.dim))

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def current_skew(self) -> torch.Tensor:
        if not self.has_rot or self.skew_raw is None:
            return torch.zeros((self.dim, self.dim), device=self.shift.device, dtype=torch.float32)
        return self.mask * (self.skew_raw - self.skew_raw.T)

    def reg_loss(self) -> torch.Tensor:
        loss = 0.5 * self.l2_sum * ((self.shift ** 2).sum() + (self.log_scale ** 2).sum())
        if self.has_rot:
            sk = self.current_skew()
            loss = loss + 0.5 * self.l2_sum * 0.5 * (sk ** 2).sum()
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            scale = self.log_scale.clamp(-2.0, 2.0).exp()
            y = x.float() - self.shift.view(1, 1, -1)
            if self.has_rot:
                sk = self.current_skew()
                rot = torch.matrix_exp(sk.cpu()).to(sk.device) if sk.device.type == "mps" else torch.matrix_exp(sk)
                y = torch.matmul(y, rot)
            out = scale.view(1, 1, -1) * y
        return out.to(orig_dtype)


def causal_support_pool(train_rows: list[dict], val_rows: list[dict]) -> tuple[list[dict], dict]:
    """Return train trials strictly preceding the day's earliest validation block (zero within-day look-ahead!)."""
    if not val_rows:
        return list(train_rows), {"mode": "no_val_blocks", "n_causal": len(train_rows), "n_total": len(train_rows)}
    min_val_blk = min(int(r["block"]) for r in val_rows)
    earlier = [r for r in train_rows if int(r["block"]) < min_val_blk]
    if earlier:
        return earlier, {"mode": "strict_earlier_blocks", "min_val_blk": min_val_blk, "n_causal": len(earlier), "n_total": len(train_rows)}
    # Fallback only if val is literally in the very first block of the day
    return list(train_rows), {"mode": "fallback_val_first_blk", "min_val_blk": min_val_blk, "n_causal": 0, "n_total": len(train_rows)}


def eval_with_predictions(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    val_by_day: dict[int, list[dict]],
    adapters_by_day: dict[int, nn.Module],
    days: list[int],
    tok: subword_ctc.CharTokenizer,
    dataset_idx: int,
    device: torch.device,
    lm_scorer: ctc_lm_decoder.LMScorer | None,
    *,
    alpha: float,
    beta: float,
    beam_width: int = 24,
    near_split_day: int = 39,
) -> tuple[dict, list[dict]]:
    """Evaluate per-day adapters and return (summary_metrics, full_per_trial_predictions)."""
    all_lps, all_refs, trial_days, trial_blks = [], [], [], []
    for d in days:
        rows_d = val_by_day.get(d, [])
        if not rows_d:
            continue
        lps_d, refs_d = lca.collect_ctc_log_probs(
            frozen_ndt, frozen_head, rows_d, adapters_by_day[d], tok, dataset_idx, device
        )
        all_lps.extend(lps_d)
        all_refs.extend(refs_d)
        trial_days.extend([d] * len(refs_d))
        trial_blks.extend([int(r["block"]) for r in rows_d])

    greedy_hyps = []
    for lp in all_lps:
        best = lp.argmax(axis=-1).tolist()
        collapsed, prev = [], subword_ctc.BLANK_ID
        for tid in best:
            if tid != subword_ctc.BLANK_ID and tid != prev:
                collapsed.append(tid)
            prev = tid
        greedy_hyps.append(tok.decode(collapsed))

    if lm_scorer is not None:
        beam_res = ctc_lm_decoder.decode_log_probs_in_chunks(
            all_lps, tok, lm_scorer, chunk_size=32, beam_width=beam_width, alpha=alpha, beta=beta
        )
        lm_hyps = [r.text for r in beam_res]
    else:
        lm_hyps = greedy_hyps

    preds = [
        {"day": trial_days[i], "block": trial_blks[i], "ref": all_refs[i], "greedy": greedy_hyps[i], "lm": lm_hyps[i]}
        for i in range(len(all_refs))
    ]

    def _sub(fn):
        idx = [i for i, p in enumerate(preds) if fn(p["day"])]
        if not idx:
            return None
        r_s = [preds[i]["ref"] for i in idx]
        g_s = [preds[i]["greedy"] for i in idx]
        l_s = [preds[i]["lm"] for i in idx]
        gs = subword_ctc.score_ctc_predictions(r_s, g_s)
        ls = subword_ctc.score_ctc_predictions(r_s, l_s)
        return {
            "n_trials": len(idx),
            "greedy_cer": round(gs["cer"], 4),
            "greedy_ctc_wer": round(gs["ctc_wer"], 4),
            "greedy_raw_wer": round(gs["wer"], 4),
            "lm_cer": round(ls["cer"], 4),
            "lm_ctc_wer": round(ls["ctc_wer"], 4),
            "lm_raw_wer": round(ls["wer"], 4),
        }

    return {
        "all": _sub(lambda _d: True),
        "near": _sub(lambda d: d < near_split_day),
        "far": _sub(lambda d: d >= near_split_day),
    }, preds


def paired_bootstrap_ci(
    preds_a: list[dict],
    preds_b: list[dict],
    *,
    field: str = "lm",
    metric: str = "ctc_wer",
    n_boot: int = 1000,
    seed: int = 123,
) -> dict:
    """Compute paired trial-level bootstrap 95% CI for (metric(A) - metric(B)) in percentage points."""
    assert len(preds_a) == len(preds_b)
    err_fn = subword_ctc.char_errors if metric == "cer" else subword_ctc.ctc_word_errors
    ea = np.array([err_fn(p["ref"], p[field]) for p in preds_a], dtype=np.float64)
    eb = np.array([err_fn(p["ref"], p[field]) for p in preds_b], dtype=np.float64)
    diff_pt = (ea[:, 0].sum() / max(1.0, ea[:, 1].sum()) - eb[:, 0].sum() / max(1.0, eb[:, 1].sum())) * 100.0
    rng = np.random.default_rng(seed)
    n = len(preds_a)
    deltas = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ma = ea[idx, 0].sum() / max(1.0, ea[idx, 1].sum())
        mb = eb[idx, 0].sum() / max(1.0, eb[idx, 1].sum())
        deltas[k] = (ma - mb) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"diff_pp": round(float(diff_pt), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "sig": bool(hi < 0 or lo > 0)}


# ---------------------------------------------------------------- Main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="brandman_2024_text")
    ap.add_argument("--data-dir", type=Path, default=Path("/mnt/bigd/bit-e2e/data/raw"))
    ap.add_argument("--init", type=Path, default=Path("/mnt/bigd/bit-e2e/checkpoints/ssl_human/BEST_core"))
    ap.add_argument("--src-dir", type=Path, default=Path("/mnt/bigd/bit-e2e/results/mechinterp/phase2/shared_lie_manifold_t15"))
    ap.add_argument("--lm-model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--past-days", type=int, default=30)
    ap.add_argument("--near-split-day", type=int, default=39)
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--shots", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--support-seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--l2-res-sum", type=float, default=5e-2, help="Shared sum-reduced Frobenius L2 for ALL residual/full/affine adapters")
    ap.add_argument("--lr-res", type=float, default=1e-3, help="Shared residual LR for ALL residual/full/affine adapters")
    ap.add_argument("--affine-epochs", type=int, default=35)
    ap.add_argument("--causal-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("/mnt/bigd/bit-e2e/results/mechinterp/phase2/lietrack_gonogo_t15"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out = args.out.resolve()
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    src = args.src_dir.resolve()
    device = torch.device(args.device)

    ds = slm.load_chronological_dataset(args.dataset, args.data_dir.resolve(), None)
    dim = int(ds["train"][0]["spikes"].shape[1])
    train_by_day, val_by_day = {}, {}
    for r in ds["train"]:
        train_by_day.setdefault(int(r["day_idx"]), []).append(r)
    for r in ds["val"]:
        val_by_day.setdefault(int(r["day_idx"]), []).append(r)

    num_days = len(train_by_day)
    assert num_days == 45, f"Expected 45 T15 sessions, got {num_days}"
    future_days_all = list(range(args.past_days, num_days))
    future_days = [future_days_all[0], args.near_split_day] if args.smoke else future_days_all
    anchor_day = args.past_days - 1

    # Audit within-day causal pools
    causal_pools, causal_audit = {}, {}
    for d in future_days:
        causal_pools[d], causal_audit[str(d)] = causal_support_pool(train_by_day[d], val_by_day.get(d, []))
    n_strict = sum(1 for v in causal_audit.values() if v["mode"] == "strict_earlier_blocks")
    say(f"Within-day causal audit: {n_strict}/{len(future_days)} future days have strictly earlier calibration blocks.")

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX[args.dataset])

    m0_ndt, m0_head = lgd.build_ctc_model(args.init.resolve(), tok, device, seed=args.seed, dataset_name=args.dataset)
    ck = torch.load(src / "m0_ckpt.pt", map_location=device, weights_only=False)
    m0_ndt.encoder.load_state_dict(ck["encoder"])
    m0_head.load_state_dict(ck["head"])
    ldt._freeze_model(m0_ndt, m0_head)

    # Load cached Lie manifold r=8
    z_lie = np.load(src / f"manifold_r{args.rank}.npz", allow_pickle=True)
    exp_lie = {k: z_lie[k] for k in ("B_rot", "B_sh", "B_sc", "coords", "skews", "shifts", "scales")}
    B_r, B_s, B_c, _ = ltb.normalize_exported_generators(exp_lie)
    B_rand = slm.make_random_generators_like({"B_rot": B_r, "B_sh": B_s, "B_sc": B_c}, seed=800 + args.rank)
    sk0, sh0, sc0 = exp_lie["skews"][anchor_day], exp_lie["shifts"][anchor_day], exp_lie["scales"][anchor_day]

    # STEP 1: Train (or load cached) MATCHED Low-Rank Affine Subspace on EXACT same past d0..29!
    aff_cache = src / f"affine_manifold_r{args.rank}.npz"
    if aff_cache.exists() and not args.smoke:
        say(f"Loading cached matched affine manifold from {aff_cache}")
        z_aff = np.load(aff_cache, allow_pickle=True)
        exp_aff = {k: z_aff[k] for k in ("A_basis", "B_sh", "B_sc", "coords", "Ws", "shifts", "scales")}
        aff_past_cer = float(z_aff["best_past_cer"]) if "best_past_cer" in z_aff else float("nan")
    else:
        past_train = [r for d in range(args.past_days) for r in train_by_day[d]]
        past_val = [r for d in range(args.past_days) for r in val_by_day.get(d, [])]
        say(f"=== STEP 1: Training MATCHED Low-Rank Affine Subspace (r={args.rank}) on past d0..{anchor_day} ===")
        exp_aff, aff_past_cer = train_matched_affine_manifold(
            m0_ndt, m0_head, past_train, past_val, args.past_days, dim, args.rank, tok, dataset_idx, device,
            epochs=3 if args.smoke else args.affine_epochs, lr=3e-3, batch_size=32, seed=args.seed,
        )
        if not args.smoke:
            np.savez(aff_cache, **exp_aff, best_past_cer=np.array(aff_past_cer))
    aff_c_std = np.maximum(1e-3, np.std(exp_aff["coords"], axis=0))
    A_r = exp_aff["A_basis"] * aff_c_std[:, None, None]
    A_s = exp_aff["B_sh"] * aff_c_std[:, None]
    A_c = exp_aff["B_sc"] * aff_c_std[:, None]
    W0_aff, sh0_aff, sc0_aff = exp_aff["Ws"][anchor_day], exp_aff["shifts"][anchor_day], exp_aff["scales"][anchor_day]

    # Load bug-fixed CausalLMScorer (batch_size=48, deterministic, bounded cache)
    lm_scorer = ctc_lm_decoder.CausalLMScorer(args.lm_model, device=device, batch_size=48)

    # STEP 2: Split-half zero-leakage LM tuning on past d0..29 val (tune on half A, report on half B!)
    past_val_days = list(range(args.past_days))
    past_ads = {d: lca.static_param_adapter(exp_lie["skews"][d], exp_lie["shifts"][d], exp_lie["scales"][d]) for d in past_val_days}
    past_lps, past_refs = [], []
    for d in past_val_days:
        rows_d = val_by_day.get(d, [])
        if rows_d:
            lps_d, refs_d = lca.collect_ctc_log_probs(m0_ndt, m0_head, rows_d, past_ads[d], tok, dataset_idx, device)
            past_lps.extend(lps_d)
            past_refs.extend(refs_d)
    idx_all = list(range(len(past_lps)))
    random.Random(args.seed).shuffle(idx_all)
    half = len(idx_all) // 2
    tune_idx = idx_all[: min(40 if args.smoke else 200, half)]
    eval_idx = idx_all[half : half + (40 if args.smoke else 200)]

    grid = [(1.0, 0.8), (1.4, 1.6)] if args.smoke else [
        (a, b) for a in (0.6, 1.0, 1.4, 1.8) for b in (0.0, 0.8, 1.6, 2.4)
    ]
    best_wer, best_alpha, best_beta = 999.0, 1.0, 0.8
    tune_grid = []
    for a, b in grid:
        res_t = ctc_lm_decoder.decode_log_probs_in_chunks(
            [past_lps[i] for i in tune_idx], tok, lm_scorer, chunk_size=32, beam_width=args.beam_width, alpha=a, beta=b
        )
        sc = subword_ctc.score_ctc_predictions([past_refs[i] for i in tune_idx], [r.text for r in res_t])
        tune_grid.append({"alpha": a, "beta": b, "ctc_wer": round(sc["ctc_wer"], 4), "raw_wer": round(sc["wer"], 4), "cer": round(sc["cer"], 4)})
        if sc["ctc_wer"] < best_wer:
            best_wer, best_alpha, best_beta = sc["ctc_wer"], a, b
    # Evaluate on DISJOINT past-val half B
    res_held = ctc_lm_decoder.decode_log_probs_in_chunks(
        [past_lps[i] for i in eval_idx], tok, lm_scorer, chunk_size=32, beam_width=args.beam_width, alpha=best_alpha, beta=best_beta
    )
    past_held_sc = subword_ctc.score_ctc_predictions([past_refs[i] for i in eval_idx], [r.text for r in res_held])
    say(
        f"[LM Tune (split-half past d0..29)] best alpha={best_alpha}, beta={best_beta} "
        f"-> Held-half Past CTC-WER={past_held_sc['ctc_wer']*100:.2f}% (raw WER={past_held_sc['wer']*100:.2f}%, CER={past_held_sc['cer']*100:.2f}%)"
    )

    # Operating point on M0 d0..9
    m0_id_ads = {d: lca.static_param_adapter(np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim)) for d in range(10)}
    m0_d09_res, m0_d09_preds = eval_with_predictions(
        m0_ndt, m0_head, val_by_day, m0_id_ads, list(range(10)), tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    say(
        f"[M0 d0..9 Operating Point] Greedy CER={m0_d09_res['all']['greedy_cer']*100:.2f}% / CTC-WER={m0_d09_res['all']['greedy_ctc_wer']*100:.2f}% "
        f"-> Clinical LM-Beam CTC-WER={m0_d09_res['all']['lm_ctc_wer']*100:.2f}% (raw={m0_d09_res['all']['lm_raw_wer']*100:.2f}%, CER={m0_d09_res['all']['lm_cer']*100:.2f}%)"
    )

    summary: dict = {
        "provenance_note": "BEST_core SSL encoder saw unlabeled spikes from all 45 sessions; supervised M0 saw d0..9 labels; manifolds saw d0..29 labels; d30..44 are strictly label-unseen.",
        "causal_within_day_audit": causal_audit,
        "affine_past_val_cer": round(aff_past_cer, 4),
        "lm_tune": {"alpha": best_alpha, "beta": best_beta, "held_past_half": past_held_sc, "grid": tune_grid},
        "m0_d0_9": m0_d09_res,
        "subspace_ceiling": {},
        "rolling_gate": {},
        "wire_preserving_causal": {},
    }

    def _save_progress():
        (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Hold baselines (Lie d29 and Affine d29)
    hold_lie_res, hold_lie_preds = eval_with_predictions(
        m0_ndt, m0_head, val_by_day, {d: lca.static_param_adapter(sk0, sh0, sc0) for d in future_days},
        future_days, tok, dataset_idx, device, lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width,
    )
    hold_aff_res, hold_aff_preds = eval_with_predictions(
        m0_ndt, m0_head, val_by_day,
        {d: CleanAffineSubspaceAdapter(W0_aff, sh0_aff, sc0_aff, np.zeros((0, dim, dim)), np.zeros((0, dim)), np.zeros((0, dim)), use_residual=False) for d in future_days},
        future_days, tok, dataset_idx, device, lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width,
    )
    (pred_dir / "hold_lie.json").write_text(json.dumps(hold_lie_preds))
    summary["hold_lie"] = hold_lie_res
    summary["hold_affine"] = hold_aff_res
    _save_progress()
    say(f"[Hold d29] Lie-anchor LM CTC-WER={hold_lie_res['all']['lm_ctc_wer']*100:.2f}% (CER={hold_lie_res['all']['greedy_cer']*100:.2f}%) | Affine-anchor LM CTC-WER={hold_aff_res['all']['lm_ctc_wer']*100:.2f}% (CER={hold_aff_res['all']['greedy_cer']*100:.2f}%)")

    # STEP 3: Pure Subspace Ceiling (r=8 Lie vs r=8 Matched Affine vs r=8 Random, full day train, ZERO residual!)
    say("=== STEP 3: Pure Subspace Ceiling (Fixed Lie r=8 vs Matched Affine r=8 vs Random r=8) ===")
    ceil_steps = 15 if args.smoke else 80
    ceil_maps = {"fixed_lie_r8": {}, "fixed_affine_r8": {}, "random_lie_r8": {}}
    for d in future_days:
        ceil_maps["fixed_lie_r8"][d] = optimize_clean_adapter(
            m0_ndt, m0_head, train_by_day[d],
            CleanLieAdapter(sk0, sh0, sc0, B_r, B_s, B_c, l2_coord=1e-3, use_residual=False),
            tok, dataset_idx, device, steps=ceil_steps, lr_coord=0.10,
        )
        ceil_maps["fixed_affine_r8"][d] = optimize_clean_adapter(
            m0_ndt, m0_head, train_by_day[d],
            CleanAffineSubspaceAdapter(W0_aff, sh0_aff, sc0_aff, A_r, A_s, A_c, l2_coord=1e-3, use_residual=False),
            tok, dataset_idx, device, steps=ceil_steps, lr_coord=0.10,
        )
        ceil_maps["random_lie_r8"][d] = optimize_clean_adapter(
            m0_ndt, m0_head, train_by_day[d],
            CleanLieAdapter(sk0, sh0, sc0, *B_rand, l2_coord=1e-3, use_residual=False),
            tok, dataset_idx, device, steps=ceil_steps, lr_coord=0.10,
        )
    ceil_preds = {}
    for cname, cmap in ceil_maps.items():
        res_c, p_c = eval_with_predictions(
            m0_ndt, m0_head, val_by_day, cmap, future_days, tok, dataset_idx, device,
            lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width,
        )
        summary["subspace_ceiling"][cname] = res_c
        ceil_preds[cname] = p_c
        (pred_dir / f"ceiling_{cname}.json").write_text(json.dumps(p_c))
        say(f"[Ceiling {cname:16s}] CER={res_c['all']['greedy_cer']*100:.2f}% | LM CTC-WER={res_c['all']['lm_ctc_wer']*100:.2f}% (Near {res_c['near']['lm_ctc_wer']*100:.1f}%, Far {res_c['far']['lm_ctc_wer']*100:.1f}%)")
    summary["subspace_ceiling"]["lie_vs_affine_ci"] = paired_bootstrap_ci(ceil_preds["fixed_lie_r8"], ceil_preds["fixed_affine_r8"])
    _save_progress()

    # STEP 4: Multi-Seed Decisive Go/No-Go Rolling Gate (N in {5, 20}, STRICT within-day causal pools!)
    shots_list = [5] if args.smoke else list(args.shots)
    seeds_list = [42] if args.smoke else list(args.support_seeds)
    say(f"=== STEP 4: Multi-Seed Decisive Go/No-Go Rolling Gate (shots={shots_list}, seeds={seeds_list}, shared l2_res_sum={args.l2_res_sum}, lr_res={args.lr_res}) ===")

    method_names = [
        "fixed_lie_r8",
        "fixed_affine_r8",
        "lietrack_nofold",
        "lietrack_pinned_fold",
        "affinetrack_nofold",
        "residual_only_so512",
        "random_basis_plus_res",
        "rolling_b2t_affine",
    ]

    for n_shots in shots_list:
        steps_n = 10 if args.smoke else (25 if n_shots <= 10 else 40)
        seed_summaries = {m: [] for m in method_names}
        seed_preds_all = {m: [] for m in method_names}
        seed_diags = {m: [] for m in method_names}

        for s_idx, s_val in enumerate(seeds_list):
            supports = {}
            for d in future_days:
                pool = causal_pools[d]
                rng_d = random.Random(s_val + 3000 * d + n_shots)
                supports[d] = rng_d.sample(pool, min(n_shots, len(pool))) if len(pool) >= n_shots else list(pool)

            # Independent rolling states for EVERY method!
            st_flie = (sk0, sh0, sc0)
            st_faff = (W0_aff, sh0_aff, sc0_aff)
            st_ltnf = (sk0, sh0, sc0)
            st_ltpf = (sk0, sh0, sc0)
            Br_pf, Bs_pf, Bc_pf = B_r.copy(), B_s.copy(), B_c.copy()
            st_atnf = (W0_aff, sh0_aff, sc0_aff)
            st_reso = (sk0, sh0, sc0)
            st_rres = (sk0, sh0, sc0)
            st_b2t = RollingAffineAdapter.init_from_so_state(sk0, sh0, sc0)

            ads = {m: {} for m in method_names}
            diags_s = {m: [] for m in method_names}
            n_folds = 0

            for d in future_days:
                # 1. Fixed Lie r=8
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanLieAdapter(*st_flie, B_r, B_s, B_c, l2_coord=1e-2, use_residual=False),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, seed=s_val,
                )
                ads["fixed_lie_r8"][d] = ad
                st_flie = ad.export_numpy()
                diags_s["fixed_lie_r8"].append(ad.diagnostics())

                # 2. Matched Fixed Affine Subspace r=8
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanAffineSubspaceAdapter(*st_faff, A_r, A_s, A_c, l2_coord=1e-2, use_residual=False),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, seed=s_val,
                )
                ads["fixed_affine_r8"][d] = ad
                st_faff = ad.export_numpy()
                diags_s["fixed_affine_r8"].append(ad.diagnostics())

                # 3. LieTrack (No-Fold)
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanLieAdapter(*st_ltnf, B_r, B_s, B_c, l2_coord=1e-2, l2_res_sum=args.l2_res_sum, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=args.lr_res, seed=s_val,
                )
                ads["lietrack_nofold"][d] = ad
                st_ltnf = ad.export_numpy()
                diags_s["lietrack_nofold"].append(ad.diagnostics())

                # 4. LieTrack (Pinned + Orthogonalized Folding)
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanLieAdapter(*st_ltpf, Br_pf, Bs_pf, Bc_pf, l2_coord=1e-2, l2_res_sum=args.l2_res_sum, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=args.lr_res, seed=s_val,
                )
                ads["lietrack_pinned_fold"][d] = ad
                st_ltpf = ad.export_numpy()
                diags_s["lietrack_pinned_fold"].append(ad.diagnostics())
                res_np = ad.export_residual_numpy()
                if res_np is not None:
                    Br_pf, Bs_pf, Bc_pf, did_fold = fold_residual_pinned(
                        Br_pf, Bs_pf, Bc_pf, *res_np, pinned_rank=args.rank, max_tail=8, min_rel_norm=0.25
                    )
                    n_folds += int(did_fold)

                # 5. Matched AffineTrack (No-Fold) — exact same residual L2 & LR!
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanAffineSubspaceAdapter(*st_atnf, A_r, A_s, A_c, l2_coord=1e-2, l2_res_sum=args.l2_res_sum, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=args.lr_res, seed=s_val,
                )
                ads["affinetrack_nofold"][d] = ad
                st_atnf = ad.export_numpy()
                diags_s["affinetrack_nofold"].append(ad.diagnostics())

                # 6. Residual-Only SO(512) (NO basis — exact same l2_res_sum & lr_res!)
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanLieAdapter(*st_reso, np.zeros((0, dim, dim)), np.zeros((0, dim)), np.zeros((0, dim)), l2_res_sum=args.l2_res_sum, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_res=args.lr_res, seed=s_val,
                )
                ads["residual_only_so512"][d] = ad
                st_reso = ad.export_numpy()
                diags_s["residual_only_so512"].append(ad.diagnostics())

                # 7. Random-Basis + Residual SO(512) (Fable control!)
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    CleanLieAdapter(*st_rres, *B_rand, l2_coord=1e-2, l2_res_sum=args.l2_res_sum, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=args.lr_res, seed=s_val,
                )
                ads["random_basis_plus_res"][d] = ad
                st_rres = ad.export_numpy()
                diags_s["random_basis_plus_res"].append(ad.diagnostics())

                # 8. Independent Rolling B2T Affine (properly chained `(A, b)`!)
                ad = optimize_clean_adapter(
                    m0_ndt, m0_head, supports[d],
                    RollingAffineAdapter(*st_b2t, l2_res_sum=args.l2_res_sum),
                    tok, dataset_idx, device, steps=steps_n, lr_res=args.lr_res, seed=s_val,
                )
                ads["rolling_b2t_affine"][d] = ad
                st_b2t = ad.export_chained_numpy()
                diags_s["rolling_b2t_affine"].append(ad.diagnostics())

            for m in method_names:
                res_m, p_m = eval_with_predictions(
                    m0_ndt, m0_head, val_by_day, ads[m], future_days, tok, dataset_idx, device,
                    lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width,
                )
                seed_summaries[m].append(res_m)
                seed_preds_all[m].extend(p_m)
                seed_diags[m].append({
                    "mean_basis_fro": round(float(np.mean([x["basis_fro"] for x in diags_s[m]])), 3),
                    "mean_res_fro": round(float(np.mean([x["res_fro"] for x in diags_s[m]])), 3),
                    "n_folds": n_folds if m == "lietrack_pinned_fold" else 0,
                })
                (pred_dir / f"N{n_shots}_{m}_s{s_val}.json").write_text(json.dumps(p_m))

            say(
                f"[N={n_shots} seed={s_val}] LM CTC-WER | "
                f"FixLie={seed_summaries['fixed_lie_r8'][-1]['all']['lm_ctc_wer']*100:.2f}% "
                f"FixAff={seed_summaries['fixed_affine_r8'][-1]['all']['lm_ctc_wer']*100:.2f}% | "
                f"LT-NoFold={seed_summaries['lietrack_nofold'][-1]['all']['lm_ctc_wer']*100:.2f}% "
                f"LT-Fold={seed_summaries['lietrack_pinned_fold'][-1]['all']['lm_ctc_wer']*100:.2f}% (folds={n_folds}) "
                f"AffTrk={seed_summaries['affinetrack_nofold'][-1]['all']['lm_ctc_wer']*100:.2f}% "
                f"ResOnlySO={seed_summaries['residual_only_so512'][-1]['all']['lm_ctc_wer']*100:.2f}% "
                f"Rnd+Res={seed_summaries['random_basis_plus_res'][-1]['all']['lm_ctc_wer']*100:.2f}% "
                f"RollB2TAff={seed_summaries['rolling_b2t_affine'][-1]['all']['lm_ctc_wer']*100:.2f}%"
            )

        # Aggregate across seeds + paired bootstrap CIs on the pooled multi-seed trials!
        agg_n = {}
        for m in method_names:
            def _mean_k(split_k, metric_k):
                vals = [r[split_k][metric_k] for r in seed_summaries[m] if r[split_k] is not None]
                return round(float(np.mean(vals)), 4) if vals else None
            agg_n[m] = {
                "all_greedy_cer": _mean_k("all", "greedy_cer"),
                "all_lm_ctc_wer": _mean_k("all", "lm_ctc_wer"),
                "all_lm_raw_wer": _mean_k("all", "lm_raw_wer"),
                "near_lm_ctc_wer": _mean_k("near", "lm_ctc_wer"),
                "far_lm_ctc_wer": _mean_k("far", "lm_ctc_wer"),
                "mean_basis_fro": round(float(np.mean([d["mean_basis_fro"] for d in seed_diags[m]])), 3),
                "mean_res_fro": round(float(np.mean([d["mean_res_fro"] for d in seed_diags[m]])), 3),
                "per_seed": seed_summaries[m],
            }

        # Key paired CIs (pooled across seeds)
        cis = {
            "fixed_lie_vs_fixed_affine_lm_wer": paired_bootstrap_ci(seed_preds_all["fixed_lie_r8"], seed_preds_all["fixed_affine_r8"], field="lm", metric="ctc_wer"),
            "fixed_lie_vs_fixed_affine_cer": paired_bootstrap_ci(seed_preds_all["fixed_lie_r8"], seed_preds_all["fixed_affine_r8"], field="greedy", metric="cer"),
            "lt_nofold_vs_affinetrack_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], seed_preds_all["affinetrack_nofold"], field="lm", metric="ctc_wer"),
            "lt_nofold_vs_res_only_so_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], seed_preds_all["residual_only_so512"], field="lm", metric="ctc_wer"),
            "lt_nofold_vs_res_only_so_cer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], seed_preds_all["residual_only_so512"], field="greedy", metric="cer"),
            "lt_nofold_vs_rnd_plus_res_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], seed_preds_all["random_basis_plus_res"], field="lm", metric="ctc_wer"),
            "lt_nofold_vs_rolling_b2t_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], seed_preds_all["rolling_b2t_affine"], field="lm", metric="ctc_wer"),
            "lt_fold_vs_lt_nofold_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_pinned_fold"], seed_preds_all["lietrack_nofold"], field="lm", metric="ctc_wer"),
            "lt_nofold_vs_hold_lm_wer": paired_bootstrap_ci(seed_preds_all["lietrack_nofold"], hold_lie_preds * len(seeds_list), field="lm", metric="ctc_wer"),
        }
        summary["rolling_gate"][f"N={n_shots}"] = {"methods": agg_n, "paired_cis": cis}
        _save_progress()

    # STEP 5: Wire-Preserving Causal Array-Boundary Control (3 wire-paired shuffle seeds!)
    say("=== STEP 5: Wire-Preserving Causal Array-Boundary Control (keeping all 256/256 TX<->SBP wires paired) ===")
    wp_masks = build_wire_preserving_masks(shuffle_seeds=[42] if args.smoke else [42, 43, 44])
    wp_preds = {}
    for cname, cmask in wp_masks.items():
        ads_c = {}
        for d in future_days:
            ads_c[d] = optimize_clean_adapter(
                m0_ndt, m0_head, train_by_day[d],
                CleanMaskedSOAdapter(cmask, l2_sum=1e-4),
                tok, dataset_idx, device, steps=20 if args.smoke else args.causal_steps, lr_res=3e-3,
            )
        res_c, p_c = eval_with_predictions(
            m0_ndt, m0_head, val_by_day, ads_c, future_days, tok, dataset_idx, device,
            lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width,
        )
        res_c["n_rot_params"] = int(cmask.sum()) // 2
        summary["wire_preserving_causal"][cname] = res_c
        wp_preds[cname] = p_c
        (pred_dir / f"causal_{cname}.json").write_text(json.dumps(p_c))
        say(
            f"[Wire-Preserving {cname:28s} | {res_c['n_rot_params']:6d}p] "
            f"CER={res_c['all']['greedy_cer']*100:.2f}% | LM CTC-WER={res_c['all']['lm_ctc_wer']*100:.2f}% "
            f"(Near {res_c['near']['lm_ctc_wer']*100:.1f}%, Far {res_c['far']['lm_ctc_wer']*100:.1f}%)"
        )
    shuf_keys = [k for k in wp_preds if k.startswith("wire_shuffled_")]
    shuf_pooled = [p for k in shuf_keys for p in wp_preds[k]]
    summary["wire_preserving_causal"]["anat_vs_wire_shuf_ci"] = paired_bootstrap_ci(
        wp_preds["anatomical_4x_so128"] * len(shuf_keys), shuf_pooled, field="lm", metric="ctc_wer"
    )
    summary["wire_preserving_causal"]["anat_vs_wire_shuf_cer_ci"] = paired_bootstrap_ci(
        wp_preds["anatomical_4x_so128"] * len(shuf_keys), shuf_pooled, field="greedy", metric="cer"
    )
    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    _save_progress()

    # Write clean report
    lines = [
        "# LieTrack Decisive Go/No-Go Gate Report (T15 20-Month Benchmark)",
        "",
        f"> **Provenance:** {summary['provenance_note']}",
        f"> **LM:** `{args.lm_model}` (`alpha={best_alpha}`, `beta={best_beta}` tuned on split-half A of past `d0..29` val; held-half B CTC-WER `{past_held_sc['ctc_wer']*100:.2f}%`, raw WER `{past_held_sc['wer']*100:.2f}%`).",
        f"> **M0 (`d0..9` val):** Greedy `{m0_d09_res['all']['greedy_cer']*100:.2f}%` CER / `{m0_d09_res['all']['greedy_ctc_wer']*100:.2f}%` CTC-WER → **Clinical LM-Beam `{m0_d09_res['all']['lm_ctc_wer']*100:.2f}%` CTC-WER** (`{m0_d09_res['all']['lm_raw_wer']*100:.2f}%` raw WER, `{m0_d09_res['all']['lm_cer']*100:.2f}%` CER).",
        f"> **Hold `d29` (`d30..44`):** Lie anchor `{hold_lie_res['all']['lm_ctc_wer']*100:.2f}%` LM CTC-WER (`{hold_lie_res['all']['greedy_cer']*100:.2f}%` CER) | Affine anchor `{hold_aff_res['all']['lm_ctc_wer']*100:.2f}%` LM CTC-WER (`{hold_aff_res['all']['greedy_cer']*100:.2f}%` CER).",
        "",
        "## 1. Pure Subspace Ceiling (Full Day Train, `r=8`, ZERO Residual)",
        "",
        "| Subspace (`r=8`) | All Greedy CER | **All LM CTC-WER** | Near LM CTC-WER | Far LM CTC-WER |",
        "|---|---:|---:|---:|---:|",
    ]
    for cname in ("fixed_lie_r8", "fixed_affine_r8", "random_lie_r8"):
        r = summary["subspace_ceiling"][cname]
        lines.append(
            f"| `{cname}` | {r['all']['greedy_cer']*100:.2f}% | **{r['all']['lm_ctc_wer']*100:.2f}%** | "
            f"{r['near']['lm_ctc_wer']*100:.2f}% | {r['far']['lm_ctc_wer']*100:.2f}% |"
        )
    ci_c = summary["subspace_ceiling"]["lie_vs_affine_ci"]
    lines.append(f"\n- Paired Bootstrap `fixed_lie_r8 - fixed_affine_r8`: `{ci_c['diff_pp']:+.2f} pp` (95% CI `{ci_c['ci95']}`, sig=`{ci_c['sig']}`)")

    for n_shots in shots_list:
        block = summary["rolling_gate"][f"N={n_shots}"]
        lines += [
            "",
            f"## 2. Multi-Seed Rolling Gate (`N = {n_shots}`, {len(seeds_list)} seeds, shared `l2_res_sum={args.l2_res_sum}`, `lr_res={args.lr_res}`, strict causal pools)",
            "",
            "| Method | All Greedy CER | **All LM CTC-WER** | Near / Far LM CTC-WER | `||c·B||_F` | `||res||_F` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in method_names:
            rm = block["methods"][m]
            lines.append(
                f"| `{m}` | {rm['all_greedy_cer']*100:.2f}% | **{rm['all_lm_ctc_wer']*100:.2f}%** | "
                f"{rm['near_lm_ctc_wer']*100:.1f}% / {rm['far_lm_ctc_wer']*100:.1f}% | {rm['mean_basis_fro']:.2f} | {rm['mean_res_fro']:.2f} |"
            )
        lines.append("")
        lines.append("**Key Paired 95% Bootstrap CIs (negative = first method better):**")
        for ck, cv in block["paired_cis"].items():
            lines.append(f"- `{ck}`: `{cv['diff_pp']:+.2f} pp` (95% CI `{cv['ci95']}`, sig=`{cv['sig']}`)")

    lines += [
        "",
        "## 3. Wire-Preserving Causal Array-Boundary Control (`d30..44`, from identity)",
        "",
        "| Mask | Rot Params | All Greedy CER | **All LM CTC-WER** | Near / Far LM CTC-WER |",
        "|---|---:|---:|---:|---:|",
    ]
    for cname in wp_masks:
        r = summary["wire_preserving_causal"][cname]
        lines.append(
            f"| `{cname}` | {r['n_rot_params']:,} | {r['all']['greedy_cer']*100:.2f}% | **{r['all']['lm_ctc_wer']*100:.2f}%** | "
            f"{r['near']['lm_ctc_wer']*100:.1f}% / {r['far']['lm_ctc_wer']*100:.1f}% |"
        )
    ci_w = summary["wire_preserving_causal"]["anat_vs_wire_shuf_ci"]
    ci_wc = summary["wire_preserving_causal"]["anat_vs_wire_shuf_cer_ci"]
    lines.append(f"\n- Paired Bootstrap `anatomical_4x_so128 - wire_shuffled_4x_so128`: LM CTC-WER `{ci_w['diff_pp']:+.2f} pp` (95% CI `{ci_w['ci95']}`, sig=`{ci_w['sig']}`) | Greedy CER `{ci_wc['diff_pp']:+.2f} pp` (95% CI `{ci_wc['ci95']}`, sig=`{ci_wc['sig']}`)")
    lines.append(f"\n- Elapsed: `{summary['elapsed_min']:.2f} min`")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"GO/NO-GO GATE DONE in {summary['elapsed_min']:.2f} min! Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

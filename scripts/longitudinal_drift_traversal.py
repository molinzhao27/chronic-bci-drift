#!/usr/bin/env python
"""Longitudinal Neural Drift Manifold Traversal on SO(D) (T12, 24 chronological days / 119 days).

Investigates the geometry, intrinsic dimensionality, and online traversability of chronic implant drift:

  Stage 0 — Base Encoder M0 (anchor days 0..5, Apr 28 - May 26):
    - Train Stage-1 char(28) CTC encoder M0 on early days 0..5 ONLY (BIT-test is NEVER touched).
    - Freeze M0 permanently; save `m0_ckpt.pt` so downstream analyses reuse it cleanly.

  Stage 1 — Full 24-Day SO(256) Drift Trajectory (frozen M0):
    - Fit independent per-day OrthogonalDayAdapter parameters Q_d = exp(Omega_d), shift_d, log_scale_d
      for every day d in 0..23 (zero parameter sharing across days; save `trajectory.npz`).

  Stage 2 — Drift Physics & Intrinsic Lie-Algebra Dimensionality:
    - Diffusion scaling law: geodesic MSD ||log(Q_i^T Q_j)||_F^2 vs calendar lag dt across all 276 day pairs
      (power-law exponent beta: ~1 Brownian diffusion, ~2 ballistic drift, <1 bounded/sub-diffusive).
    - Step-to-step tangent autocorrelation cos(log(Q_{d-1}^T Q_d), log(Q_d^T Q_{d+1})).
    - Strictly causal tangent-space PCA on PAST days 0..15 ONLY -> measure out-of-sample variance captured
      R^2_OOS(k) and subspace-projected oracle CER on UNSEEN FUTURE days 16..23 vs isotropic chance.

  Stage 3 — Dense Anchor-Sparse Geodesic Interpolation (all 24 days):
    - Given only K = {2, 3, 5, 8} calibrated anchor days across 119 days, interpolate every intermediate day
      zero-shot along the SO(256) geodesic Q_a exp(alpha * log(Q_a^T Q_b)) vs hold-past-anchor & oracle.

  Stage 4 — Traversing the Past-Learned k-D Lie Drift Subspace on Unseen Future Days (16..23):
    - Strictly causal: subspace basis learned ONLY from days 0..15; start point = Q_15 (last past day).
    - (4a) Few-shot supervised traversal (N in {1, 3, 5, 10, 20} labeled trials/day):
           subspace_k4, subspace_k8, subspace_k12, subspace_k8_decoupled (24 scalars)
           vs hold_last (N=0), random_subspace_k8 (null), full_so256 (33k params), and oracle_full_day.
    - (4b) Zero-label (unsupervised!) test-time traversal on unlabeled future-day spikes:
           confidence-filtered CTC pseudo-label self-training & blank-anchored entropy minimization (TENT)
           inside the learned k-D Lie drift subspace vs random subspace vs unconstrained full SO(256).

Usage:
    ~/envs/bit-mac/bin/python scripts/longitudinal_drift_traversal.py \
        --epochs 80 --adapt-epochs 50 --batch-size 64 --device mps \
        --out results/mechinterp/phase2/longitudinal_traversal
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))
sys.path.insert(0, str(ROOT / "scripts"))

import longitudinal_geodesic_drift as lgd  # noqa: E402
import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import day_adapter, subword_ctc  # noqa: E402
from bit_experiments.t12_data import load_cache  # noqa: E402


def say(msg: str) -> None:
    print(f"[traversal {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Lie-algebra packing & PCA helpers

def so_geodesic_dist(Q1: np.ndarray, Q2: np.ndarray) -> float:
    """Exact Riemannian geodesic distance ||log(Q1^T Q2)||_F on SO(D) via eigenvalues (~100x faster than logm)."""
    eigvals = np.linalg.eigvals(Q1.T @ Q2)
    angles = np.angle(eigvals)
    return float(np.sqrt(np.sum(angles * angles)))


def pack_skew_triu(skew: np.ndarray) -> np.ndarray:
    """Pack skew-symmetric (..., D, D) matrix into strict upper triangle (..., D*(D-1)//2) scaled by sqrt(2)
    so Euclidean L2 norm equals exact Frobenius norm of the full skew-symmetric matrix."""
    d = skew.shape[-1]
    iu = np.triu_indices(d, k=1)
    return skew[..., iu[0], iu[1]] * math.sqrt(2.0)


def unpack_skew_triu(vec: np.ndarray, d: int) -> np.ndarray:
    """Inverse of `pack_skew_triu`: reconstruct skew-symmetric (..., D, D) matrix from scaled upper triangle."""
    iu = np.triu_indices(d, k=1)
    out = np.zeros(vec.shape[:-1] + (d, d), dtype=vec.dtype)
    vals = vec / math.sqrt(2.0)
    out[..., iu[0], iu[1]] = vals
    out[..., iu[1], iu[0]] = -vals
    return out


def fit_tangent_subspace(
    skews_past: np.ndarray,
    shifts_past: np.ndarray,
    scales_past: np.ndarray,
) -> dict:
    """Fit orthonormal mean-centered tangent-space PCA bases strictly on past days.

    Mean-centering avoids single-day shared-anchor variance inflation when projecting unseen future days.
    """
    d = skews_past.shape[-1]
    rot_raw = pack_skew_triu(skews_past)                  # (N_past, D*(D-1)/2)
    sh_raw = shifts_past.astype(np.float64)               # (N_past, D)
    sc_raw = scales_past.astype(np.float64)               # (N_past, D)

    rot_mean = rot_raw.mean(axis=0)
    sh_mean = sh_raw.mean(axis=0)
    sc_mean = sc_raw.mean(axis=0)

    rot_vecs = rot_raw - rot_mean
    sh_vecs = sh_raw - sh_mean
    sc_vecs = sc_raw - sc_mean

    def _svd_basis(X: np.ndarray):
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        # Drop trailing zero singular mode from mean-centering (rank <= N_past - 1)
        keep = S > 1e-10 * max(1.0, float(S[0]))
        Vt, S = Vt[keep], S[keep]
        ev = (S ** 2) / max(1e-30, float(np.sum(S ** 2)))
        return Vt, S, ev

    rot_Vt, rot_S, rot_ev = _svd_basis(rot_vecs)
    sh_Vt, sh_S, sh_ev = _svd_basis(sh_vecs)
    sc_Vt, sc_S, sc_ev = _svd_basis(sc_vecs)

    # Joint normalized basis so rotation, shift, and scale contribute comparably in a single k-D coordinate
    rot_rms = max(1e-8, float(np.sqrt(np.mean(np.sum(rot_vecs ** 2, axis=1)))))
    sh_rms = max(1e-8, float(np.sqrt(np.mean(np.sum(sh_vecs ** 2, axis=1)))))
    sc_rms = max(1e-8, float(np.sqrt(np.mean(np.sum(sc_vecs ** 2, axis=1)))))
    joint_X = np.concatenate([rot_vecs / rot_rms, sh_vecs / sh_rms, sc_vecs / sc_rms], axis=1)
    joint_Vt, joint_S, joint_ev = _svd_basis(joint_X)

    n_rot = rot_vecs.shape[1]
    return {
        "dim": d,
        "n_rot": n_rot,
        "rot_mean": rot_mean,
        "sh_mean": sh_mean,
        "sc_mean": sc_mean,
        "rot_Vt": rot_Vt,
        "rot_S": rot_S,
        "rot_ev": rot_ev,
        "sh_Vt": sh_Vt,
        "sh_S": sh_S,
        "sh_ev": sh_ev,
        "sc_Vt": sc_Vt,
        "sc_S": sc_S,
        "sc_ev": sc_ev,
        "joint_Vt": joint_Vt,
        "joint_S": joint_S,
        "joint_ev": joint_ev,
        "rms": {"rot": rot_rms, "shift": sh_rms, "scale": sc_rms},
    }


def make_random_basis_like(basis: dict, k: int, seed: int = 123) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate k orthonormal random skew/shift/scale basis vectors matched to the block RMS scales."""
    rng = np.random.default_rng(seed)
    d = basis["dim"]
    n_rot = basis["n_rot"]
    R_raw = rng.standard_normal((k, n_rot))
    Q_rot, _ = np.linalg.qr(R_raw.T)
    B_rot = unpack_skew_triu(Q_rot.T[:k] * basis["rms"]["rot"], d)

    S_raw = rng.standard_normal((k, d))
    Q_sh, _ = np.linalg.qr(S_raw.T)
    B_sh = Q_sh.T[:k] * basis["rms"]["shift"]

    C_raw = rng.standard_normal((k, d))
    Q_sc, _ = np.linalg.qr(C_raw.T)
    B_sc = Q_sc.T[:k] * basis["rms"]["scale"]
    return B_rot, B_sh, B_sc


def extract_joint_basis_tensors(basis: dict, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract top-k joint basis components as (k, D, D) skew, (k, D) shift, (k, D) log_scale."""
    d = basis["dim"]
    n_rot = basis["n_rot"]
    k = min(k, basis["joint_Vt"].shape[0])
    V = basis["joint_Vt"][:k]
    rot_part = V[:, :n_rot] * basis["rms"]["rot"]
    sh_part = V[:, n_rot : n_rot + d] * basis["rms"]["shift"]
    sc_part = V[:, n_rot + d :] * basis["rms"]["scale"]
    return unpack_skew_triu(rot_part, d), sh_part, sc_part


def extract_decoupled_basis_tensors(basis: dict, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract top-k separate PCA bases for skew (k, D, D), shift (k, D), and log_scale (k, D)."""
    d = basis["dim"]
    kr = min(k, basis["rot_Vt"].shape[0])
    ks = min(k, basis["sh_Vt"].shape[0])
    kc = min(k, basis["sc_Vt"].shape[0])
    B_rot = unpack_skew_triu(basis["rot_Vt"][:kr] * basis["rms"]["rot"], d)
    B_sh = basis["sh_Vt"][:ks] * basis["rms"]["shift"]
    B_sc = basis["sc_Vt"][:kc] * basis["rms"]["scale"]
    return B_rot, B_sh, B_sc


def oos_variance_captured(X_future: np.ndarray, Vt_past: np.ndarray, ks: list[int]) -> dict[str, float]:
    """Fraction of squared energy in `X_future` captured by orthogonal projection onto top-k rows of `Vt_past`."""
    total = float(np.sum(X_future ** 2))
    if total < 1e-30:
        return {str(k): 0.0 for k in ks}
    out = {}
    for k in ks:
        kk = min(k, Vt_past.shape[0])
        Vk = Vt_past[:kk]
        proj = (X_future @ Vk.T) @ Vk
        out[str(k)] = round(float(np.sum(proj ** 2) / total), 4)
    return out


# ---------------------------------------------------------------- Subspace adapter module

class SubspaceDriftAdapter(nn.Module):
    """SO(D) drift traversal adapter restricted to a k-dimensional Lie-algebra subspace.

    When `decoupled=False`: shares a single k-vector `c` across (skew, shift, log_scale) = ONLY `k` parameters!
    When `decoupled=True`: uses separate (c_rot, c_shift, c_scale) = `3k` parameters.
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
        decoupled: bool = False,
        l2_trust: float = 1e-3,
    ):
        super().__init__()
        self.decoupled = bool(decoupled)
        self.l2_trust = float(l2_trust)
        self.register_buffer("skew0", torch.from_numpy(skew0).float())
        self.register_buffer("shift0", torch.from_numpy(shift0).float())
        self.register_buffer("scale0", torch.from_numpy(scale0).float())
        self.register_buffer("B_rot", torch.from_numpy(B_rot).float())
        self.register_buffer("B_sh", torch.from_numpy(B_sh).float())
        self.register_buffer("B_sc", torch.from_numpy(B_sc).float())

        if self.decoupled:
            self.c_rot = nn.Parameter(torch.zeros(B_rot.shape[0]))
            self.c_sh = nn.Parameter(torch.zeros(B_sh.shape[0]))
            self.c_sc = nn.Parameter(torch.zeros(B_sc.shape[0]))
        else:
            self.c = nn.Parameter(torch.zeros(B_rot.shape[0]))
        self._current_day_idx = None

    def using(self, day_idx=None):
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            yield

        return _ctx()

    def current_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.decoupled:
            skew = self.skew0 + torch.einsum("k,kij->ij", self.c_rot, self.B_rot)
            shift = self.shift0 + torch.einsum("k,kd->d", self.c_sh, self.B_sh)
            log_scale = self.scale0 + torch.einsum("k,kd->d", self.c_sc, self.B_sc)
        else:
            skew = self.skew0 + torch.einsum("k,kij->ij", self.c, self.B_rot)
            shift = self.shift0 + torch.einsum("k,kd->d", self.c, self.B_sh)
            log_scale = self.scale0 + torch.einsum("k,kd->d", self.c, self.B_sc)
        skew = 0.5 * (skew - skew.transpose(-1, -2))
        return skew, shift, log_scale

    def reg_loss(self) -> torch.Tensor:
        if self.l2_trust <= 0:
            return self.skew0.new_zeros(())
        if self.decoupled:
            return self.l2_trust * ((self.c_rot ** 2).mean() + (self.c_sh ** 2).mean() + (self.c_sc ** 2).mean())
        return self.l2_trust * (self.c ** 2).mean()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skew, shift, log_scale = self.current_params()
        if skew.device.type == "mps":
            rot = torch.matrix_exp(skew.cpu()).to(skew.device)
        else:
            rot = torch.matrix_exp(skew)
        scale = log_scale.clamp(-2.0, 2.0).exp()
        orig_dtype = x.dtype
        xv = x.float()
        yv = scale.view(1, 1, -1) * torch.matmul(xv - shift.view(1, 1, -1), rot)
        return yv.to(orig_dtype)

    @torch.no_grad()
    def export_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sk, sh, sc = self.current_params()
        return sk.cpu().numpy().astype(np.float64), sh.cpu().numpy().astype(np.float64), sc.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------- Joint 24-day trajectory fitter

def fit_all_day_adapters(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    train_rows: list[dict],
    val_by_day: dict[int, list[dict]],
    num_days: int,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 3e-3,
    l2_identity: float = 1e-4,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict]:
    """Freeze `frozen_ndt` + `frozen_head`; fit independent per-day SO(256) adapters jointly across all days."""
    t0 = time.time()
    prev_ndt_grad = [p.requires_grad for p in frozen_ndt.parameters()]
    prev_head_grad = [p.requires_grad for p in frozen_head.parameters()]
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    for p in frozen_ndt.parameters():
        p.requires_grad_(False)
    for p in frozen_head.parameters():
        p.requires_grad_(False)

    adapter = day_adapter.OrthogonalDayAdapter(num_days=num_days, dim=256, scale_mode="channel", l2_identity=l2_identity).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, math.ceil(len(train_rows) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    rng = random.Random(seed)
    # Track best per-day adapter state independently by each day's val CER!
    best_cer = {d: float("inf") for d in range(num_days)}
    best_ep = {d: 0 for d in range(num_days)}
    best_skews = np.zeros((num_days, 256, 256), dtype=np.float64)
    best_shifts = np.zeros((num_days, 256), dtype=np.float64)
    best_scales = np.zeros((num_days, 256), dtype=np.float64)

    all_val_rows = [r for d in sorted(val_by_day) for r in val_by_day[d]]

    try:
        for ep in range(1, epochs + 1):
            frozen_ndt.eval()
            frozen_head.eval()
            adapter.train()
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_rows = [train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(batch_rows, tok, dataset_idx, device)
                with adapter.using(b["day_idx"]):
                    h, m, *_ = frozen_ndt.encoder(
                        b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                    )
                log_probs = F.log_softmax(frozen_head(h).float(), dim=-1)
                in_lens = m.sum(dim=1).to(torch.long)
                tgt_lens = b["target_lengths"]
                valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
                if not bool(valid.any()):
                    continue
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                loss = lgd._ctc_loss_safe(
                    log_probs.index_select(0, idx), b["targets"].index_select(0, idx),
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
                    day_cers = []
                    for d in range(num_days):
                        rows_d = val_by_day[d]
                        b = s1.collate_ctc(rows_d, tok, dataset_idx, device)
                        with adapter.using(b["day_idx"]):
                            h, m, *_ = frozen_ndt.encoder(
                                b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                            )
                        lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                        in_lens = m.sum(dim=1).to(torch.long)
                        hyps = subword_ctc.greedy_ctc_decode(lp, in_lens, tok)
                        res = subword_ctc.score_ctc_predictions(b["sentences"], hyps)
                        day_cers.append(res["cer"])
                        if res["cer"] < best_cer[d]:
                            best_cer[d] = res["cer"]
                            best_ep[d] = ep
                            raw = adapter.skew_raw[d].detach().float().cpu().numpy()
                            best_skews[d] = (raw - raw.T).astype(np.float64)
                            best_shifts[d] = adapter.shift[d].detach().float().cpu().numpy().astype(np.float64)
                            best_scales[d] = adapter.log_scale[d].detach().float().cpu().numpy().astype(np.float64)
                if ep % 10 == 0 or ep == epochs:
                    say(f"[24-day traj] ep {ep:2d}/{epochs} | mean day CER={np.mean(day_cers)*100:.2f}% "
                        f"(best mean={np.mean(list(best_cer.values()))*100:.2f}%, {time.time()-t0:.0f}s)")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
        for p, g in zip(frozen_ndt.parameters(), prev_ndt_grad):
            p.requires_grad_(g)
        for p, g in zip(frozen_head.parameters(), prev_head_grad):
            p.requires_grad_(g)

    traj = {"skews": best_skews, "shifts": best_shifts, "log_scales": best_scales}
    info = {
        "per_day_best_cer": {str(d): round(best_cer[d], 4) for d in range(num_days)},
        "per_day_best_ep": {str(d): best_ep[d] for d in range(num_days)},
        "mean_best_cer": round(float(np.mean(list(best_cer.values()))), 4),
        "seconds": round(time.time() - t0, 1),
    }
    return traj, info


# ---------------------------------------------------------------- Traversal optimizers (Few-Shot & Zero-Label)

def _freeze_model(ndt: nn.Module, head: nn.Module):
    for p in ndt.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(False)
    ndt.eval()
    head.eval()


def run_fewshot_traversal(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    support_rows: list[dict],
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    steps: int = 35,
    lr: float = 0.08,
    is_full_ortho: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize `adapter_mod` (either k-D SubspaceDriftAdapter or full OrthogonalDayAdapter) on `support_rows`."""
    _freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter_mod = adapter_mod.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter_mod)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)
    b = s1.collate_ctc(support_rows, tok, dataset_idx, device)
    d0 = torch.zeros_like(b["day_idx"])

    try:
        adapter_mod.train()
        for _ in range(steps):
            with adapter_mod.using(d0):
                h, m, *_ = frozen_ndt.encoder(
                    b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                )
            lp = F.log_softmax(frozen_head(h).float(), dim=-1)
            in_lens = m.sum(dim=1).to(torch.long)
            tgt_lens = b["target_lengths"]
            valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
            if not bool(valid.any()):
                break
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

    if is_full_ortho:
        raw = adapter_mod.skew_raw[0].detach().float().cpu().numpy()
        return (
            (raw - raw.T).astype(np.float64),
            adapter_mod.shift[0].detach().float().cpu().numpy().astype(np.float64),
            adapter_mod.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
        )
    return adapter_mod.export_numpy()


def run_unsupervised_pseudo_ctc(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    unlabeled_rows: list[dict],
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    rounds: int = 2,
    steps_per_round: int = 12,
    lr: float = 0.05,
    batch_size: int = 64,
    is_full_ortho: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZERO-LABEL EM-style CTC self-training along `adapter_mod` using ONLY unlabeled spikes (zero text labels!)."""
    _freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter_mod = adapter_mod.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter_mod)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)

    try:
        for _rd in range(rounds):
            # E-step: decode unlabeled spikes with current adapter & score mean non-blank confidence
            adapter_mod.eval()
            pseudo_rows = []
            confs = []
            with torch.no_grad():
                for i in range(0, len(unlabeled_rows), batch_size):
                    chunk = unlabeled_rows[i : i + batch_size]
                    b = s1.collate_ctc(chunk, tok, dataset_idx, device)
                    d0 = torch.zeros_like(b["day_idx"])
                    with adapter_mod.using(d0):
                        h, m, *_ = frozen_ndt.encoder(
                            b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                        )
                    lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                    probs = lp.exp()
                    in_lens = m.sum(dim=1).to(torch.long)
                    hyps = subword_ctc.greedy_ctc_decode(lp, in_lens, tok)
                    for j, hyp in enumerate(hyps):
                        L = int(in_lens[j].item())
                        if len(hyp.strip()) < 6:
                            continue
                        p_seq = probs[j, :L]
                        top_p, top_id = p_seq.max(dim=-1)
                        nb = top_id != subword_ctc.BLANK_ID
                        if not bool(nb.any()):
                            continue
                        conf = float(top_p[nb].mean().item())
                        pseudo_rows.append({"spikes": chunk[j]["spikes"], "sentence": hyp, "day_idx": 0})
                        confs.append(conf)
            if len(pseudo_rows) < 8:
                break
            # Keep top 50% highest-confidence pseudo-labeled trials
            thresh = float(np.median(confs))
            kept = [r for r, c in zip(pseudo_rows, confs) if c >= thresh]

            # M-step: take gradient steps on adapter parameters ONLY
            adapter_mod.train()
            rng = random.Random(42 + _rd)
            for _st in range(steps_per_round):
                sample = rng.sample(kept, min(batch_size, len(kept)))
                b = s1.collate_ctc(sample, tok, dataset_idx, device)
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

    if is_full_ortho:
        raw = adapter_mod.skew_raw[0].detach().float().cpu().numpy()
        return (
            (raw - raw.T).astype(np.float64),
            adapter_mod.shift[0].detach().float().cpu().numpy().astype(np.float64),
            adapter_mod.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
        )
    return adapter_mod.export_numpy()


def run_unsupervised_tent(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    unlabeled_rows: list[dict],
    adapter_mod: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    steps: int = 25,
    lr: float = 0.04,
    batch_size: int = 64,
    blank_anchor_weight: float = 5.0,
    is_full_ortho: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZERO-LABEL blank-anchored frame entropy minimization (TENT on SO(256)) using ONLY unlabeled spikes."""
    _freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter_mod = adapter_mod.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter_mod)
    opt = torch.optim.Adam(adapter_mod.parameters(), lr=lr)

    # Measure initial mean blank probability on a reference batch so entropy minimization cannot collapse to all-blank
    ref_chunk = unlabeled_rows[: min(batch_size, len(unlabeled_rows))]
    b_ref = s1.collate_ctc(ref_chunk, tok, dataset_idx, device)
    d0_ref = torch.zeros_like(b_ref["day_idx"])
    try:
        adapter_mod.eval()
        with torch.no_grad():
            with adapter_mod.using(d0_ref):
                h0, m0, *_ = frozen_ndt.encoder(
                    b_ref["spikes"], b_ref["spikes_mask"], b_ref["spikes_timestamp"], b_ref["dataset_name"], force_mask=False
                )
            p0 = F.softmax(frozen_head(h0).float(), dim=-1)
            mf0 = m0.bool()
            target_blank = float(p0[..., subword_ctc.BLANK_ID][mf0].mean().item())

        adapter_mod.train()
        rng = random.Random(77)
        for _ in range(steps):
            sample = rng.sample(unlabeled_rows, min(batch_size, len(unlabeled_rows)))
            b = s1.collate_ctc(sample, tok, dataset_idx, device)
            d0 = torch.zeros_like(b["day_idx"])
            with adapter_mod.using(d0):
                h, m, *_ = frozen_ndt.encoder(
                    b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                )
            lp = F.log_softmax(frozen_head(h).float(), dim=-1)
            p = lp.exp()
            mf = m.bool()
            ent = -(p[mf] * lp[mf]).sum(dim=-1).mean()
            blank_pen = (p[..., subword_ctc.BLANK_ID][mf].mean() - target_blank) ** 2
            loss = ent + blank_anchor_weight * blank_pen + adapter_mod.reg_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_mod.parameters(), 2.0)
            opt.step()
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth

    if is_full_ortho:
        raw = adapter_mod.skew_raw[0].detach().float().cpu().numpy()
        return (
            (raw - raw.T).astype(np.float64),
            adapter_mod.shift[0].detach().float().cpu().numpy().astype(np.float64),
            adapter_mod.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
        )
    return adapter_mod.export_numpy()


def _make_full_ortho_init(skew0: np.ndarray, shift0: np.ndarray, scale0: np.ndarray, l2_trust: float = 1e-3):
    """Build a 1-day full OrthogonalDayAdapter initialized at (skew0, shift0, scale0) with trust-region L2 to start."""
    ad = day_adapter.OrthogonalDayAdapter(num_days=1, dim=skew0.shape[0], scale_mode="channel", l2_identity=0.0)
    with torch.no_grad():
        ad.skew_raw[0].copy_(torch.from_numpy(0.5 * skew0).float())
        ad.shift[0].copy_(torch.from_numpy(shift0).float())
        ad.log_scale[0].copy_(torch.from_numpy(scale0).float())
    # Attach trust-region anchor regularizer relative to start point
    ad.register_buffer("_skew_anchor", torch.from_numpy(skew0).float())
    ad.register_buffer("_shift_anchor", torch.from_numpy(shift0).float())
    ad.register_buffer("_scale_anchor", torch.from_numpy(scale0).float())

    def _trust_reg():
        sk = ad.skew_raw[0] - ad.skew_raw[0].T
        return l2_trust * (
            ((sk - ad._skew_anchor) ** 2).mean()
            + ((ad.shift[0] - ad._shift_anchor) ** 2).mean()
            + ((ad.log_scale[0] - ad._scale_anchor) ** 2).mean()
        )

    ad.reg_loss = _trust_reg  # type: ignore[method-assign]
    return ad


# ---------------------------------------------------------------- Evaluation helper over multi-day set

def eval_day_dict(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    val_by_day: dict[int, list[dict]],
    params_by_day: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    days: list[int],
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    is_rot_matrix: bool = False,
) -> dict:
    """Evaluate per-day params across `days` and compute pooled corpus CER/WER + per-day mean CER.

    If `is_rot_matrix=True`, first element of tuple is a direct SO(D) matrix Q (avoids logm/expm roundtrip).
    """
    all_refs, all_hyps = [], []
    per_day = {}
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    class _FixedOrthoAdapter(nn.Module):
        def __init__(self, rot: np.ndarray, shift: np.ndarray, log_scale: np.ndarray):
            super().__init__()
            self.register_buffer("rot", torch.from_numpy(rot).float())
            self.register_buffer("shift", torch.from_numpy(shift).float())
            self.register_buffer("scale", torch.from_numpy(log_scale).float().clamp(-2.0, 2.0).exp())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            xv = x.float()
            yv = self.scale.view(1, 1, -1) * torch.matmul(xv - self.shift.view(1, 1, -1), self.rot)
            return yv.to(orig_dtype)

    for d in days:
        rows_d = val_by_day.get(d, [])
        if not rows_d:
            continue
        mat, sh, sc = params_by_day[d]
        rot = mat if is_rot_matrix else lgd.so_exp(mat)
        ad = _FixedOrthoAdapter(rot, sh, sc).to(device)
        frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, ad)
        try:
            hyps, refs = [], []
            for i in range(0, len(rows_d), 32):
                b = s1.collate_ctc(rows_d[i : i + 32], tok, dataset_idx, device)
                with torch.no_grad():
                    h, m, *_ = frozen_ndt.encoder(
                        b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                    )
                lp = F.log_softmax(frozen_head(h).float(), dim=-1)
                hyps.extend(subword_ctc.greedy_ctc_decode(lp, m.sum(dim=1).to(torch.long), tok))
                refs.extend(b["sentences"])
            all_hyps.extend(hyps)
            all_refs.extend(refs)
            per_day[str(d)] = round(subword_ctc.score_ctc_predictions(refs, hyps)["cer"], 4)
        finally:
            frozen_ndt.encoder.smooth_and_noise = orig_smooth
    pooled = subword_ctc.score_ctc_predictions(all_refs, all_hyps)
    pooled["per_day_cer"] = per_day
    pooled["mean_day_cer"] = round(float(np.mean(list(per_day.values()))), 4)
    return pooled


# ---------------------------------------------------------------- Main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/t12_b2t24_cache.h5")
    ap.add_argument("--init", type=Path, default=ROOT / "checkpoints/ssl_human/BEST_core")
    ap.add_argument("--epochs", type=int, default=80, help="Base encoder M0 training epochs on days 0..5")
    ap.add_argument("--adapt-epochs", type=int, default=50, help="Joint 24-day SO(256) trajectory fitting epochs")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adapt-lr", type=float, default=3e-3)
    ap.add_argument("--base-days", type=int, default=6, help="Days 0..base_days-1 train M0")
    ap.add_argument("--past-days", type=int, default=16, help="Days 0..past_days-1 build drift subspace; rest are unseen future")
    ap.add_argument("--fewshot-steps", type=int, default=35)
    ap.add_argument("--unsup-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=ROOT / "results/mechinterp/phase2/longitudinal_traversal")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = load_cache(args.cache)
    ds.pop("test", None)  # BIT-test is strictly locked and never touched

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
    assert all_days == list(range(num_days)), f"Expected contiguous days 0..{num_days-1}"
    ordinals = np.array([day_ordinals[d] for d in all_days], dtype=np.float64)
    dates = [dt.date.fromordinal(int(o)).isoformat() for o in ordinals]

    base_days = list(range(args.base_days))
    past_days = list(range(args.past_days))
    future_days = list(range(args.past_days, num_days))
    anchor_day = args.past_days - 1  # Last observed past day (day 15)

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX["willett_2023_text"])

    say(f"Device={device} | {num_days} days ({dates[0]}..{dates[-1]}, {int(ordinals[-1]-ordinals[0])}d span) | "
        f"base=0..{base_days[-1]} | past=0..{past_days[-1]} | unseen future={future_days[0]}..{future_days[-1]}")

    # ---------------- Stage 0: Base encoder M0 on days 0..base_days-1 ----------------
    m0_ckpt = out / "m0_ckpt.pt"
    if m0_ckpt.exists():
        say(f"Loading cached M0 from {m0_ckpt}")
        m0_ndt, m0_head = lgd.build_ctc_model(args.init, tok, device, seed=args.seed)
        ck = torch.load(m0_ckpt, map_location=device, weights_only=False)
        m0_ndt.encoder.load_state_dict(ck["encoder"])
        m0_head.load_state_dict(ck["head"])
        m0_info = ck["info"]
    else:
        say(f"=== STAGE 0: Training base encoder M0 on days 0..{base_days[-1]} ===")
        base_tr = [r for d in base_days for r in train_by_day[d]]
        base_va = [r for d in base_days for r in val_by_day[d]]
        m0_ndt, m0_head, m0_info = lgd.train_era_encoder(
            f"M0(d0..{base_days[-1]})", base_tr, base_va, args.init, tok, dataset_idx, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        )
        torch.save({"encoder": m0_ndt.encoder.state_dict(), "head": m0_head.state_dict(), "info": m0_info}, m0_ckpt)

    # Unadapted baseline across all 24 days
    zeros_sk = np.zeros((256, 256), dtype=np.float64)
    zeros_v = np.zeros(256, dtype=np.float64)
    raw_all = eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in all_days}, all_days, tok, dataset_idx, device
    )
    raw_future = eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in all_days}, future_days, tok, dataset_idx, device
    )
    say(f"M0 unadapted: all-24 CER={raw_all['cer']*100:.2f}% | base d0..{base_days[-1]} mean={np.mean([raw_all['per_day_cer'][str(d)] for d in base_days])*100:.2f}% "
        f"| unseen future d{future_days[0]}..{future_days[-1]} CER={raw_future['cer']*100:.2f}%")

    # ---------------- Stage 1: Full 24-day SO(256) drift trajectory ----------------
    traj_path = out / "trajectory.npz"
    if traj_path.exists():
        say(f"Loading cached 24-day trajectory from {traj_path}")
        z = np.load(traj_path, allow_pickle=True)
        traj = {"skews": z["skews"], "shifts": z["shifts"], "log_scales": z["log_scales"]}
        traj_info = json.loads(str(z["info_json"]))
    else:
        say(f"=== STAGE 1: Fitting 24 independent per-day SO(256) adapters on frozen M0 ===")
        traj, traj_info = fit_all_day_adapters(
            m0_ndt, m0_head, ds["train"], val_by_day, num_days, tok, dataset_idx, device,
            epochs=args.adapt_epochs, batch_size=args.batch_size, lr=args.adapt_lr, seed=args.seed,
        )
        np.savez_compressed(
            traj_path,
            skews=traj["skews"],
            shifts=traj["shifts"],
            log_scales=traj["log_scales"],
            ordinals=ordinals,
            dates=np.array(dates),
            info_json=json.dumps(traj_info),
        )

    skews, shifts, scales = traj["skews"], traj["shifts"], traj["log_scales"]
    Qs = np.stack([lgd.so_exp(skews[d]) for d in all_days], axis=0)

    oracle_all = eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (skews[d], shifts[d], scales[d]) for d in all_days}, all_days, tok, dataset_idx, device
    )
    oracle_future = eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (skews[d], shifts[d], scales[d]) for d in all_days}, future_days, tok, dataset_idx, device
    )
    say(f"Oracle per-day SO(256): all-24 CER={oracle_all['cer']*100:.2f}% | future d{future_days[0]}..{future_days[-1]} CER={oracle_future['cer']*100:.2f}%")

    # ---------------- Stage 2: Drift Physics & Intrinsic Lie-Algebra Dimensionality ----------------
    say("=== STAGE 2: Diffusion scaling law + Causal Lie-algebra PCA (past 0..15 -> future 16..23) ===")
    pair_dt, pair_geo2, pair_sh2, pair_sc2 = [], [], [], []
    for i in range(num_days):
        for j in range(i + 1, num_days):
            dt_ij = float(ordinals[j] - ordinals[i])
            g_ij = so_geodesic_dist(Qs[i], Qs[j])
            s_ij = float(np.linalg.norm(shifts[j] - shifts[i]))
            c_ij = float(np.linalg.norm(scales[j] - scales[i]))
            pair_dt.append(dt_ij)
            pair_geo2.append(g_ij ** 2)
            pair_sh2.append(s_ij ** 2)
            pair_sc2.append(c_ij ** 2)

    pair_dt_a = np.array(pair_dt)
    pair_geo2_a = np.array(pair_geo2)
    pair_sh2_a = np.array(pair_sh2)
    pair_sc2_a = np.array(pair_sc2)

    # Power-law fit: log(MSD) = a + beta * log(dt)
    pos = (pair_dt_a > 0) & (pair_geo2_a > 1e-12)
    beta_geo, intercept_geo = np.polyfit(np.log(pair_dt_a[pos]), np.log(pair_geo2_a[pos]), 1)
    beta_sh, _ = np.polyfit(np.log(pair_dt_a[pos]), np.log(np.maximum(1e-12, pair_sh2_a[pos])), 1)
    beta_sc, _ = np.polyfit(np.log(pair_dt_a[pos]), np.log(np.maximum(1e-12, pair_sc2_a[pos])), 1)

    # Binned MSD curve for reporting/plotting
    msd_bins = []
    for lo, hi in [(1, 10), (10, 20), (20, 35), (35, 55), (55, 80), (80, 125)]:
        m = (pair_dt_a >= lo) & (pair_dt_a < hi)
        if m.any():
            msd_bins.append({
                "lag_range": f"{lo}-{hi}d",
                "mean_dt": round(float(pair_dt_a[m].mean()), 1),
                "n_pairs": int(m.sum()),
                "mean_geo_dist": round(float(np.sqrt(pair_geo2_a[m]).mean()), 3),
                "mean_geo_msd": round(float(pair_geo2_a[m].mean()), 2),
                "mean_shift_msd": round(float(pair_sh2_a[m].mean()), 4),
                "mean_scale_msd": round(float(pair_sc2_a[m].mean()), 4),
            })

    # Consecutive step tangent autocorrelations
    step_omegas = [lgd.so_log(Qs[d].T @ Qs[d + 1]) for d in range(num_days - 1)]
    lag1_cos = [lgd.lie_cosine(step_omegas[i], step_omegas[i + 1]) for i in range(len(step_omegas) - 1)]
    lag2_cos = [lgd.lie_cosine(step_omegas[i], step_omegas[i + 2]) for i in range(len(step_omegas) - 2)]
    # Distance from anchor day 0 over time
    dist_from_d0 = [round(so_geodesic_dist(Qs[0], Qs[d]), 3) for d in all_days]

    # Causal mean-centered Lie-algebra PCA strictly on past days 0..anchor_day (days 0..15)
    basis = fit_tangent_subspace(skews[: args.past_days], shifts[: args.past_days], scales[: args.past_days])

    # Out-of-sample projection of UNSEEN FUTURE days 16..23 (mean-centered at past mean, AND zero-anchor step increments!)
    fut_rot = pack_skew_triu(skews[args.past_days :]) - basis["rot_mean"]
    fut_sh = shifts[args.past_days :] - basis["sh_mean"]
    fut_sc = scales[args.past_days :] - basis["sc_mean"]
    fut_joint = np.concatenate(
        [fut_rot / basis["rms"]["rot"], fut_sh / basis["rms"]["shift"], fut_sc / basis["rms"]["scale"]], axis=1
    )
    ks_check = [1, 2, 4, 6, 8, 12, 15]
    oos_rot_r2 = oos_variance_captured(fut_rot, basis["rot_Vt"], ks_check)
    oos_sh_r2 = oos_variance_captured(fut_sh, basis["sh_Vt"], ks_check)
    oos_sc_r2 = oos_variance_captured(fut_sc, basis["sc_Vt"], ks_check)
    oos_joint_r2 = oos_variance_captured(fut_joint, basis["joint_Vt"], ks_check)

    # Also test daily increment subspace (zero shared mean/anchor): past steps 0->1..14->15 vs future steps 15->16..22->23
    step_vecs = np.stack([pack_skew_triu(w) for w in step_omegas], axis=0)
    _, _, step_Vt = np.linalg.svd(step_vecs[: args.past_days - 1], full_matrices=False)
    oos_step_r2 = oos_variance_captured(step_vecs[args.past_days - 1 :], step_Vt, [1, 2, 4, 8, 12, 15])
    chance_rot_k8 = round(8.0 / basis["n_rot"], 6)

    # Subspace-projected oracle CER ceiling on unseen future days (restricting future Q_d - Q_anchor to past PCA basis!)
    subspace_ceiling = {}
    fut_rot_from_anc = pack_skew_triu(skews[args.past_days :] - skews[anchor_day])
    fut_sh_from_anc = shifts[args.past_days :] - shifts[anchor_day]
    fut_sc_from_anc = scales[args.past_days :] - scales[anchor_day]
    for k in [2, 4, 8, 12, 15]:
        proj_params = {}
        Vr = basis["rot_Vt"][: min(k, basis["rot_Vt"].shape[0])]
        Vs = basis["sh_Vt"][: min(k, basis["sh_Vt"].shape[0])]
        Vc = basis["sc_Vt"][: min(k, basis["sc_Vt"].shape[0])]
        for idx_f, d in enumerate(future_days):
            r_hat = unpack_skew_triu((fut_rot_from_anc[idx_f] @ Vr.T) @ Vr, 256)
            s_hat = (fut_sh_from_anc[idx_f] @ Vs.T) @ Vs
            c_hat = (fut_sc_from_anc[idx_f] @ Vc.T) @ Vc
            proj_params[d] = (skews[anchor_day] + r_hat, shifts[anchor_day] + s_hat, scales[anchor_day] + c_hat)
        res_k = eval_day_dict(m0_ndt, m0_head, val_by_day, proj_params, future_days, tok, dataset_idx, device)
        subspace_ceiling[f"k={k}"] = {"cer": res_k["cer"], "wer": res_k["wer"], "mean_day_cer": res_k["mean_day_cer"]}

    say(f"Diffusion beta: geo={beta_geo:.2f}, shift={beta_sh:.2f}, scale={beta_sc:.2f} | lag1 cos={np.mean(lag1_cos):+.3f}")
    say(f"OOS future state variance captured in past SO(256) PCA: k=4:{oos_rot_r2['4']*100:.1f}%, k=8:{oos_rot_r2['8']*100:.1f}%, "
        f"k=15:{oos_rot_r2['15']*100:.1f}% | daily-step OOS R^2 (k=8): {oos_step_r2['8']*100:.1f}% (chance: {chance_rot_k8*100:.3f}%)")
    say(f"Subspace oracle ceiling on future days: k=4 CER={subspace_ceiling['k=4']['cer']*100:.2f}%, "
        f"k=8 CER={subspace_ceiling['k=8']['cer']*100:.2f}%, k=15 CER={subspace_ceiling['k=15']['cer']*100:.2f}% "
        f"(vs full oracle {oracle_future['cer']*100:.2f}%)")

    # ---------------- Stage 3: Dense Anchor-Sparse Geodesic Interpolation ----------------
    say("=== STAGE 3: Anchor-sparse geodesic interpolation across 24 days ===")
    anchor_schedules = {
        "2_anchors (d0,d23)": [0, 23],
        "3_anchors (d0,d11,d23)": [0, 11, 23],
        "5_anchors (every ~6d)": [0, 6, 12, 18, 23],
        "8_anchors (every ~3d)": [0, 3, 6, 9, 12, 15, 19, 23],
    }
    interp_results = {}
    interval_log_cache: dict[tuple[int, int], np.ndarray] = {}
    for label, anchors in anchor_schedules.items():
        held_out = [d for d in all_days if d not in anchors]
        geo_params, hold_params = {}, {}
        for d in held_out:
            # Find surrounding anchors a < d < b
            a = max(x for x in anchors if x < d)
            b = min(x for x in anchors if x > d)
            if (a, b) not in interval_log_cache:
                interval_log_cache[(a, b)] = lgd.so_log(Qs[a].T @ Qs[b])
            alpha = float((ordinals[d] - ordinals[a]) / max(1.0, ordinals[b] - ordinals[a]))
            # Exact geodesic Q_a * exp(alpha * log(Q_a^T Q_b)) passed directly as rotation matrix (no logm roundtrip!)
            Q_ab = Qs[a] @ lgd.so_exp(alpha * interval_log_cache[(a, b)])
            sh_int = (1.0 - alpha) * shifts[a] + alpha * shifts[b]
            sc_int = (1.0 - alpha) * scales[a] + alpha * scales[b]
            geo_params[d] = (Q_ab, sh_int, sc_int)
            hold_params[d] = (Qs[a], shifts[a], scales[a])
        r_geo = eval_day_dict(m0_ndt, m0_head, val_by_day, geo_params, held_out, tok, dataset_idx, device, is_rot_matrix=True)
        r_hold = eval_day_dict(m0_ndt, m0_head, val_by_day, hold_params, held_out, tok, dataset_idx, device, is_rot_matrix=True)
        r_raw = eval_day_dict(m0_ndt, m0_head, val_by_day, {d: (zeros_sk, zeros_v, zeros_v) for d in held_out}, held_out, tok, dataset_idx, device)
        r_orc = eval_day_dict(m0_ndt, m0_head, val_by_day, {d: (skews[d], shifts[d], scales[d]) for d in held_out}, held_out, tok, dataset_idx, device)
        interp_results[label] = {
            "n_held_out_days": len(held_out),
            "raw_cer": r_raw["cer"],
            "hold_past_cer": r_hold["cer"],
            "geodesic_cer": r_geo["cer"],
            "oracle_cer": r_orc["cer"],
            "geodesic_wer": r_geo["wer"],
            "hold_past_wer": r_hold["wer"],
        }
        say(f"[{label}] held-out ({len(held_out)}d): raw={r_raw['cer']*100:.2f}% | hold={r_hold['cer']*100:.2f}% | "
            f"geodesic={r_geo['cer']*100:.2f}% | oracle={r_orc['cer']*100:.2f}%")

    # ---------------- Stage 4: Traversing Learned k-D Drift Subspace on Unseen Future Days ----------------
    say(f"=== STAGE 4: Traversing past-learned drift subspace on unseen future days {future_days[0]}..{future_days[-1]} ===")
    sk0, sh0, sc0 = skews[anchor_day], shifts[anchor_day], scales[anchor_day]
    hold_future = eval_day_dict(
        m0_ndt, m0_head, val_by_day, {d: (sk0, sh0, sc0) for d in future_days}, future_days, tok, dataset_idx, device
    )
    say(f"Future baseline: raw_M0 CER={raw_future['cer']*100:.2f}% | hold_last_past (d{anchor_day}) CER={hold_future['cer']*100:.2f}% | oracle CER={oracle_future['cer']*100:.2f}%")

    # Pre-extract bases
    B_j4 = extract_joint_basis_tensors(basis, 4)
    B_j8 = extract_joint_basis_tensors(basis, 8)
    B_j12 = extract_joint_basis_tensors(basis, 12)
    B_d8 = extract_decoupled_basis_tensors(basis, 8)
    B_d15 = extract_decoupled_basis_tensors(basis, 15)
    B_rand8 = make_random_basis_like(basis, 8, seed=999)

    # 4a. Few-shot supervised traversal (N in {1, 3, 5, 10, 20})
    fewshot_methods = [
        ("subspace_joint_k4", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_j4, decoupled=False, l2_trust=1e-2), 0.10, False),
        ("subspace_joint_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_j8, decoupled=False, l2_trust=1e-2), 0.10, False),
        ("subspace_joint_k12", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_j12, decoupled=False, l2_trust=1e-2), 0.10, False),
        ("subspace_decoupled_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_d8, decoupled=True, l2_trust=1e-2), 0.08, False),
        ("subspace_decoupled_k15", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_d15, decoupled=True, l2_trust=1e-2), 0.08, False),
        ("random_subspace_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_rand8, decoupled=True, l2_trust=1e-2), 0.08, False),
        ("full_so256", lambda: _make_full_ortho_init(sk0, sh0, sc0, l2_trust=1e-2), 0.005, True),
    ]

    fewshot_results: dict[str, dict] = {}
    for n_shots in [1, 3, 5, 10, 20]:
        shot_key = f"N={n_shots}"
        fewshot_results[shot_key] = {}
        # Deterministic support sample per future day
        supports = {}
        for d in future_days:
            rng_d = random.Random(args.seed + 1000 * d + n_shots)
            supports[d] = rng_d.sample(train_by_day[d], min(n_shots, len(train_by_day[d])))

        for mname, factory, lr_m, is_full in fewshot_methods:
            adapted = {}
            for d in future_days:
                adapted[d] = run_fewshot_traversal(
                    m0_ndt, m0_head, supports[d], factory(), tok, dataset_idx, device,
                    steps=args.fewshot_steps, lr=lr_m, is_full_ortho=is_full,
                )
            res = eval_day_dict(m0_ndt, m0_head, val_by_day, adapted, future_days, tok, dataset_idx, device)
            fewshot_results[shot_key][mname] = {"cer": res["cer"], "wer": res["wer"], "mean_day_cer": res["mean_day_cer"]}
        say(
            f"[Few-shot {shot_key:4s}] hold={hold_future['cer']*100:.2f}% | "
            f"k8_joint={fewshot_results[shot_key]['subspace_joint_k8']['cer']*100:.2f}% | "
            f"k8_dec={fewshot_results[shot_key]['subspace_decoupled_k8']['cer']*100:.2f}% | "
            f"k15_dec={fewshot_results[shot_key]['subspace_decoupled_k15']['cer']*100:.2f}% | "
            f"rand_k8={fewshot_results[shot_key]['random_subspace_k8']['cer']*100:.2f}% | "
            f"full_so256={fewshot_results[shot_key]['full_so256']['cer']*100:.2f}%"
        )

    # 4b. ZERO-LABEL (Unsupervised!) Test-Time Traversal on Unseen Future Days
    say("=== STAGE 4b: ZERO-LABEL (unsupervised) traversal on unseen future days ===")
    unsup_results = {}
    for mname, factory, lr_p, lr_t, is_full in [
        ("subspace_joint_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_j8, decoupled=False, l2_trust=2e-2), 0.06, 0.04, False),
        ("subspace_decoupled_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_d8, decoupled=True, l2_trust=2e-2), 0.05, 0.03, False),
        ("subspace_decoupled_k15", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_d15, decoupled=True, l2_trust=2e-2), 0.05, 0.03, False),
        ("random_subspace_k8", lambda: SubspaceDriftAdapter(sk0, sh0, sc0, *B_rand8, decoupled=True, l2_trust=2e-2), 0.05, 0.03, False),
        ("full_so256", lambda: _make_full_ortho_init(sk0, sh0, sc0, l2_trust=2e-2), 0.002, 0.001, True),
    ]:
        # Strip sentences completely so zero labels exist in memory during unsupervised traversal
        pseudo_adapted, tent_adapted = {}, {}
        for d in future_days:
            unlabeled = [{"spikes": r["spikes"], "sentence": "", "day_idx": 0} for r in train_by_day[d]]
            pseudo_adapted[d] = run_unsupervised_pseudo_ctc(
                m0_ndt, m0_head, unlabeled, factory(), tok, dataset_idx, device,
                rounds=2, steps_per_round=max(1, args.unsup_steps // 2), lr=lr_p, is_full_ortho=is_full,
            )
            tent_adapted[d] = run_unsupervised_tent(
                m0_ndt, m0_head, unlabeled, factory(), tok, dataset_idx, device,
                steps=args.unsup_steps, lr=lr_t, is_full_ortho=is_full,
            )
        r_ps = eval_day_dict(m0_ndt, m0_head, val_by_day, pseudo_adapted, future_days, tok, dataset_idx, device)
        r_tn = eval_day_dict(m0_ndt, m0_head, val_by_day, tent_adapted, future_days, tok, dataset_idx, device)
        unsup_results[f"pseudo_ctc · {mname}"] = {"cer": r_ps["cer"], "wer": r_ps["wer"], "mean_day_cer": r_ps["mean_day_cer"]}
        unsup_results[f"tent_ent · {mname}"] = {"cer": r_tn["cer"], "wer": r_tn["wer"], "mean_day_cer": r_tn["mean_day_cer"]}
        say(f"[Zero-label {mname:22s}] pseudo-CTC CER={r_ps['cer']*100:.2f}% | TENT CER={r_tn['cer']*100:.2f}% (vs hold {hold_future['cer']*100:.2f}%)")

    # ---------------- Save summary.json & report.md ----------------
    summary = {
        "device": str(device),
        "seed": args.seed,
        "num_days": num_days,
        "dates": dates,
        "ordinals": ordinals.tolist(),
        "base_days": base_days,
        "past_days": past_days,
        "future_days": future_days,
        "m0_info": m0_info,
        "raw_all": raw_all,
        "raw_future": raw_future,
        "oracle_all": oracle_all,
        "oracle_future": oracle_future,
        "hold_future": hold_future,
        "traj_info": traj_info,
        "physics": {
            "power_law_beta_geo": round(float(beta_geo), 4),
            "power_law_beta_shift": round(float(beta_sh), 4),
            "power_law_beta_scale": round(float(beta_sc), 4),
            "lag1_step_cos_mean": round(float(np.mean(lag1_cos)), 4),
            "lag1_step_cos_sd": round(float(np.std(lag1_cos)), 4),
            "lag2_step_cos_mean": round(float(np.mean(lag2_cos)), 4),
            "dist_from_d0": dist_from_d0,
            "msd_bins": msd_bins,
        },
        "subspace_geometry": {
            "past_rot_cum_ev": {str(k): round(float(np.sum(basis["rot_ev"][: min(k, len(basis["rot_ev"]))])), 4) for k in ks_check},
            "past_joint_cum_ev": {str(k): round(float(np.sum(basis["joint_ev"][: min(k, len(basis["joint_ev"]))])), 4) for k in ks_check},
            "oos_future_rot_r2": oos_rot_r2,
            "oos_future_step_r2": oos_step_r2,
            "oos_future_shift_r2": oos_sh_r2,
            "oos_future_scale_r2": oos_sc_r2,
            "oos_future_joint_r2": oos_joint_r2,
            "isotropic_chance_rot_k8": chance_rot_k8,
            "subspace_oracle_ceiling": subspace_ceiling,
        },
        "anchor_interpolation": interp_results,
        "fewshot_traversal": fewshot_results,
        "zero_label_traversal": unsup_results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Build clean markdown report
    lines = [
        "# Longitudinal Neural Drift Manifold Traversal on SO(256) (T12, 24 Days / 119 Days)",
        "",
        f"- **Dataset:** T12 (`willett_2023_text`, 24 sessions `{dates[0]}` → `{dates[-1]}`, {int(ordinals[-1]-ordinals[0])} days; `BIT-test` locked)",
        f"- **Causal Split:** Base encoder `M0` trained on days `0..{base_days[-1]}` | Past drift-subspace basis learned ONLY on days `0..{past_days[-1]}` | Unseen future test days `{future_days[0]}..{future_days[-1]}` (142 val trials)",
        f"- **Unadapted M0 vs Oracle:** All-24 CER `{raw_all['cer']*100:.2f}%` → `{oracle_all['cer']*100:.2f}%` | Future (`d16..23`) CER `{raw_future['cer']*100:.2f}%` → hold `d15` `{hold_future['cer']*100:.2f}%` → oracle `{oracle_future['cer']*100:.2f}%`",
        "",
        "## 1. Physics of Chronic Implant Drift on SO(256)",
        "",
        f"- **Diffusion scaling exponent** ($\\mathrm{{MSD}} \\propto \\Delta t^\\beta$, 276 day pairs): `SO(256)` geodesic **$\\beta = {beta_geo:.2f}$**, shift $\\beta = {beta_sh:.2f}$, log-scale $\\beta = {beta_sc:.2f}$ ($\\beta \\approx 1$ = Brownian diffusion, $\\beta \\approx 2$ = ballistic drift).",
        f"- **Step-to-step Lie tangent autocorrelation:** lag-1 mean `{np.mean(lag1_cos):+.3f}` (±{np.std(lag1_cos):.3f}), lag-2 mean `{np.mean(lag2_cos):+.3f}`.",
        "",
        "| Calendar Lag Bin | Pairs | Mean Lag | Mean Geodesic Dist | Mean Geodesic MSD |",
        "|---|---:|---:|---:|---:|",
    ]
    for b in msd_bins:
        lines.append(f"| {b['lag_range']} | {b['n_pairs']} | {b['mean_dt']:.1f}d | {b['mean_geo_dist']:.2f} | {b['mean_geo_msd']:.1f} |")

    lines += [
        "",
        "## 2. Intrinsic Dimensionality & Out-of-Sample Future Subspace Projection",
        "",
        f"Past-learned `so(256)` PCA basis (days `0..15` only) evaluated strictly out-of-sample on unseen future days `16..23` (ambient dimension = `32,640`; isotropic random $k=8$ chance = `{chance_rot_k8*100:.3f}%`):",
        "",
        "| Subspace dim $k$ | Past `so(256)` Var | Future OOS `so(256)` $R^2$ | Future OOS Shift $R^2$ | Future OOS Scale $R^2$ | Subspace Ceiling CER (Future) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ks_check:
        sk = str(k)
        ceil_s = f"{subspace_ceiling[f'k={k}']['cer']*100:.2f}%" if f"k={k}" in subspace_ceiling else "—"
        lines.append(
            f"| {k} | {summary['subspace_geometry']['past_rot_cum_ev'][sk]*100:.1f}% | "
            f"**{oos_rot_r2[sk]*100:.1f}%** | {oos_sh_r2[sk]*100:.1f}% | {oos_sc_r2[sk]*100:.1f}% | {ceil_s} |"
        )

    lines += [
        "",
        "## 3. Dense Anchor-Sparse Geodesic Interpolation Across All 24 Days",
        "",
        "| Anchor Budget | Held-out Days | Raw M0 CER | Hold Past Anchor CER | Piecewise Geodesic CER | Oracle CER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, v in interp_results.items():
        lines.append(
            f"| {label} | {v['n_held_out_days']} | {v['raw_cer']*100:.2f}% | {v['hold_past_cer']*100:.2f}% | "
            f"**{v['geodesic_cer']*100:.2f}%** | {v['oracle_cer']*100:.2f}% |"
        )

    lines += [
        "",
        "## 4a. Few-Shot Supervised Traversal on Unseen Future Days (`d16..23`, start = `Q_15`)",
        "",
        f"Baselines on future `d16..23`: Raw `M0` = `{raw_future['cer']*100:.2f}%` | Hold `Q_15` (`N=0`) = `{hold_future['cer']*100:.2f}%` | Oracle = `{oracle_future['cer']*100:.2f}%`.",
        "",
        "| Shots $N$/day | Joint $k=4$ (4p) | Joint $k=8$ (8p) | Joint $k=12$ (12p) | Decoupled $k=8$ (24p) | Decoupled $k=15$ (45p) | Random $k=8$ (null) | Full SO(256) (33k p) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n_shots in [1, 3, 5, 10, 20]:
        r = fewshot_results[f"N={n_shots}"]
        lines.append(
            f"| {n_shots} | {r['subspace_joint_k4']['cer']*100:.2f}% | {r['subspace_joint_k8']['cer']*100:.2f}% | "
            f"{r['subspace_joint_k12']['cer']*100:.2f}% | **{r['subspace_decoupled_k8']['cer']*100:.2f}%** | "
            f"**{r['subspace_decoupled_k15']['cer']*100:.2f}%** | {r['random_subspace_k8']['cer']*100:.2f}% | "
            f"{r['full_so256']['cer']*100:.2f}% |"
        )

    lines += [
        "",
        "## 4b. Zero-Label (Unsupervised) Test-Time Traversal on Unseen Future Days (`d16..23`)",
        "",
        "| Method | Future Val CER | Future Val WER | Delta vs Hold `Q_15` |",
        "|---|---:|---:|---:|",
        f"| hold_last_past (`Q_15`, 0 steps) | {hold_future['cer']*100:.2f}% | {hold_future['wer']*100:.2f}% | +0.00 pp |",
    ]
    for k, v in unsup_results.items():
        dcer = (v["cer"] - hold_future["cer"]) * 100.0
        lines.append(f"| {k} | {v['cer']*100:.2f}% | {v['wer']*100:.2f}% | {dcer:+.2f} pp |")
    lines.append(f"| oracle_full_day (all ~350 labeled trials) | {oracle_future['cer']*100:.2f}% | {oracle_future['wer']*100:.2f}% | {(oracle_future['cer']-hold_future['cer'])*100:+.2f} pp |")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Full report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

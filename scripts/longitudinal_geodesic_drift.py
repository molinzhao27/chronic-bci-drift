#!/usr/bin/env python
"""Longitudinal Plato's Key on SO(D): geodesic interpolation & extrapolation of neural drift across 3 eras.

Tests two complementary formulations on T12 (`willett_2023_text`, 24 chronological sessions across 119 days,
2022-04-28 to 2022-08-25; split into 3 balanced chronological eras; BIT-test is NEVER touched):

  Era 1 (days  0.. 7, Apr 28 - Jun 07): 2,720 train / 127 val
  Era 2 (days  8..15, Jun 14 - Jul 21): 2,960 train / 171 val  (midpoint ~44d after Era 1)
  Era 3 (days 16..23, Jul 27 - Aug 25): 3,120 train / 142 val  (midpoint ~41d after Era 2)

Part A — Electrode-Space Geodesic Calibration (fixed Era-1 encoder M1, zero random-seed gauge):
  - Train Stage-1 char(28) CTC encoder M1 on Era 1 ONLY.
  - Freeze M1; learn single orthogonal input adapter Q_{1->2} = exp(Omega_{1->2}) in SO(256) (+ shift/scale)
    on Era 2 train, and Q_{1->3} = exp(Omega_{1->3}) on Era 3 train.
  - Interpolation test (zero-shot on Era 2 val): exp(alpha * Omega_{1->3}) for alpha in {0, 0.25, 0.5, alpha_cal, 0.75, 1.0}
    vs. raw Era 1, oracle Q_{1->2}, and angle-matched random SO(256) rotation.
  - Extrapolation test (zero-shot on Era 3 val): exp(gamma * Omega_{1->2}) for gamma in {0, 1.0 (hold Era 2), 1.5, 1+beta_cal, 2.0}
    vs. raw Era 1, hold Era 2, oracle Q_{1->3}, and angle-matched random SO(256) rotation.

Part B — 3 Separate Era Models (M1, M2, M3 anchored to BEST_core + same seed):
  - Train M1 (Era 1), M2 (Era 2), M3 (Era 3) independently with Stage-1 char(28) CTC.
  - Extract paired 384-d encoder latent states on shared val trials, fit proper SO(384) Procrustes maps
    R_{1->2}, R_{2->3}, R_{1->3} and exact Lie-algebra logs Omega = logm(R).
  - Measure Lie-algebra tangent cosine <log R_{1->2}, log R_{2->3}>_F and causally decode:
      * M1 -> M2 using half-rotation R_{1->3}^{0.5} (interpolation) vs raw / oracle R_{1->2}
      * M2 -> M3 applying R_{1->2} (and R_{1->2}^{beta_cal}) onto M2 (extrapolation) vs raw / oracle R_{2->3}.

Usage:
    ~/envs/bit-mac/bin/python scripts/longitudinal_geodesic_drift.py \
        --epochs 80 --adapt-epochs 60 --device mps \
        --out results/mechinterp/phase2/longitudinal_geodesic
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

import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import day_adapter, encoder_augment, stage1, stage2, subword_ctc  # noqa: E402
from bit_experiments.t12_data import load_cache  # noqa: E402


def say(msg: str) -> None:
    print(f"[geodesic {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- SO(D) Lie-group helpers

def fit_special_orthogonal_procrustes(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit proper SO(D) Procrustes rotation R (det=+1) + variance-matched scale + means: (X - mu_x) @ (s * R) + mu_y."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    vscale = float(np.sqrt(np.sum(Yc * Yc) / max(1e-30, np.sum(Xc * Xc))))
    return R, mu_x, mu_y, vscale


def so_log(R: np.ndarray) -> np.ndarray:
    """Principal skew-symmetric matrix logarithm log(R) in so(D) for R in SO(D)."""
    L = scipy.linalg.logm(np.asarray(R, dtype=np.float64))
    L = np.real(L)
    return 0.5 * (L - L.T)


def so_exp(Omega: np.ndarray) -> np.ndarray:
    """Matrix exponential exp(Omega) in SO(D) for skew-symmetric Omega in so(D)."""
    W = np.asarray(Omega, dtype=np.float64)
    W = 0.5 * (W - W.T)
    return np.real(scipy.linalg.expm(W))


def so_power(R: np.ndarray, alpha: float) -> np.ndarray:
    """Exact geodesic fractional power R^alpha = exp(alpha * log(R)) on SO(D)."""
    return so_exp(float(alpha) * so_log(R))


def lie_cosine(A: np.ndarray, B: np.ndarray) -> float:
    """Frobenius / Euclidean inner-product cosine between two Lie-algebra tangents or vectors."""
    a = np.asarray(A, dtype=np.float64).ravel()
    b = np.asarray(B, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def random_so_like(Omega: np.ndarray, seed: int = 0) -> np.ndarray:
    """Sample a random skew-symmetric tangent in so(D) with the exact same Frobenius norm as Omega."""
    rng = np.random.default_rng(seed)
    d = Omega.shape[0]
    G = rng.standard_normal((d, d))
    W = 0.5 * (G - G.T)
    norm_t = float(np.linalg.norm(Omega, "fro"))
    norm_w = float(np.linalg.norm(W, "fro"))
    return W * (norm_t / max(1e-12, norm_w))


# ---------------------------------------------------------------- Chronological 3-era split

def parse_day_ordinal(day_tuple) -> int:
    y, m, d = (int(x) for x in day_tuple)
    return dt.date(y, m, d).toordinal()


def split_three_eras(ds: dict[str, list[dict]]) -> tuple[dict[int, dict[str, list[dict]]], dict]:
    """Split 24 chronological T12 days into 3 equal-day eras (0..7, 8..15, 16..23)."""
    day_dates = {}
    for r in ds["train"]:
        day_dates[int(r["day_idx"])] = parse_day_ordinal(r["day"])
    all_days = sorted(day_dates)
    assert len(all_days) == 24, f"Expected 24 T12 days, got {len(all_days)}"
    era_days = {1: set(all_days[0:8]), 2: set(all_days[8:16]), 3: set(all_days[16:24])}

    eras = {}
    meta = {}
    for e, dset in era_days.items():
        tr = [r for r in ds["train"] if int(r["day_idx"]) in dset]
        va = [r for r in ds["val"] if int(r["day_idx"]) in dset]
        eras[e] = {"train": tr, "val": va}
        ords = [day_dates[d] for d in sorted(dset)]
        meta[e] = {
            "days": sorted(dset),
            "start_date": dt.date.fromordinal(min(ords)).isoformat(),
            "end_date": dt.date.fromordinal(max(ords)).isoformat(),
            "mean_ordinal": float(np.mean(ords)),
            "n_train": len(tr),
            "n_val": len(va),
        }
    dt12 = meta[2]["mean_ordinal"] - meta[1]["mean_ordinal"]
    dt23 = meta[3]["mean_ordinal"] - meta[2]["mean_ordinal"]
    dt13 = meta[3]["mean_ordinal"] - meta[1]["mean_ordinal"]
    meta["calendar"] = {
        "dt_12_days": round(dt12, 1),
        "dt_23_days": round(dt23, 1),
        "dt_13_days": round(dt13, 1),
        "alpha_interp": round(dt12 / dt13, 4),
        "beta_extrap": round(dt23 / dt12, 4),
    }
    return eras, meta


# ---------------------------------------------------------------- Model training & evaluation

def build_ctc_model(
    init_dir: Path,
    tok,
    device: torch.device,
    seed: int,
    *,
    dataset_name: str = "willett_2023_text",
):
    """Build NDT + PadMaskedSmoothing + b2t_default aug + char(28) CTC head initialized from BEST_core."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.chdir(BIT)
    config = stage1.bit_sentence_config(dataset_name)
    ndt, _ = stage1.build_encoder(config, init_dir)
    ndt.encoder.smooth_and_noise = stage2.PadMaskedSmoothing(ndt.encoder.smooth_and_noise)
    # Downcast any float64 buffers to float32 for MPS
    for mod in ndt.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is not None and buf.dtype == torch.float64:
                mod._buffers[name] = buf.float()

    encoder_augment.install_augment(ndt, "b2t_default")
    ctc_head = nn.Sequential(
        nn.LayerNorm(int(ndt.encoder.hidden_size)),
        nn.Linear(int(ndt.encoder.hidden_size), tok.vocab_size),
    )
    ndt.to(device)
    ctc_head.to(device)
    return ndt, ctc_head


def _ctc_loss_safe(log_probs: torch.Tensor, targets: torch.Tensor, in_lens: torch.Tensor, tgt_lens: torch.Tensor) -> torch.Tensor:
    """Compute CTCLoss safely on CPU when device is MPS (PyTorch MPS lacks native CTCLoss backward)."""
    loss_fn = nn.CTCLoss(blank=subword_ctc.BLANK_ID, reduction="mean", zero_infinity=True)
    if log_probs.device.type == "mps":
        return loss_fn(log_probs.transpose(0, 1).cpu(), targets.cpu(), in_lens.cpu(), tgt_lens.cpu()).to(log_probs.device)
    return loss_fn(log_probs.transpose(0, 1), targets, in_lens, tgt_lens)


@torch.no_grad()
def eval_ctc(
    rows: list[dict],
    ndt: nn.Module,
    ctc_head: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    batch_size: int = 32,
    input_transform=None,
) -> dict:
    """Greedy CTC eval on `rows`, optionally applying `input_transform` right after smoothing."""
    ndt.eval()
    ctc_head.eval()
    hyps, refs = [], []
    for i in range(0, len(rows), batch_size):
        b = s1.collate_ctc(rows[i : i + batch_size], tok, dataset_idx, device)
        spikes = b["spikes"]
        if input_transform is not None:
            with input_transform.using(torch.zeros_like(b["day_idx"])):
                h, m, *_ = ndt.encoder(spikes, b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
        else:
            h, m, *_ = ndt.encoder(spikes, b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
        log_probs = F.log_softmax(ctc_head(h).float(), dim=-1)
        in_lens = m.sum(dim=1).to(torch.long)
        hyps.extend(subword_ctc.greedy_ctc_decode(log_probs, in_lens, tok))
        refs.extend(b["sentences"])
    return subword_ctc.score_ctc_predictions(refs, hyps)


def train_era_encoder(
    label: str,
    train_rows: list[dict],
    val_rows: list[dict],
    init_dir: Path,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 5e-4,
    seed: int = 42,
    dataset_name: str = "willett_2023_text",
) -> tuple[nn.Module, nn.Module, dict]:
    """Train a Stage-1 char(28) CTC encoder on a single era's train split; select best by era val CER."""
    t0 = time.time()
    use_bf16 = device.type == "cuda"
    ndt, ctc_head = build_ctc_model(init_dir, tok, device, seed=seed, dataset_name=dataset_name)
    params = list(ndt.encoder.parameters()) + list(ctc_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    steps_per_ep = max(1, math.ceil(len(train_rows) / batch_size))
    total_steps = max(1, epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=min(0.08, 4.0 / max(1, epochs)), div_factor=25.0
    )

    rng = random.Random(seed)
    best_cer = float("inf")
    best_ep = 0
    best_sd = None

    for ep in range(1, epochs + 1):
        ndt.train()
        ctc_head.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch_rows = [train_rows[j] for j in order[i : i + batch_size]]
            b = s1.collate_ctc(batch_rows, tok, dataset_idx, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h, m, *_ = ndt.encoder(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
                log_probs = F.log_softmax(ctc_head(h).float(), dim=-1)
            in_lens = m.sum(dim=1).to(torch.long)
            tgt_lens = b["target_lengths"]
            valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
            if not bool(valid.any()):
                continue
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            loss = _ctc_loss_safe(log_probs.index_select(0, idx), b["targets"].index_select(0, idx),
                                  in_lens.index_select(0, idx), tgt_lens.index_select(0, idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        if ep % 10 == 0 or ep == epochs:
            res = eval_ctc(val_rows, ndt, ctc_head, tok, dataset_idx, device, batch_size=batch_size)
            if res["cer"] < best_cer:
                best_cer = res["cer"]
                best_ep = ep
                best_sd = (copy.deepcopy(ndt.encoder.state_dict()), copy.deepcopy(ctc_head.state_dict()))
            if ep % 20 == 0 or ep == epochs:
                say(f"[{label}] ep {ep:3d}/{epochs} | val CER={res['cer']*100:.2f}% WER={res['wer']*100:.2f}% (best {best_cer*100:.2f}% @ep{best_ep}, {time.time()-t0:.0f}s)")

    assert best_sd is not None
    ndt.encoder.load_state_dict(best_sd[0])
    ctc_head.load_state_dict(best_sd[1])
    info = {"best_epoch": best_ep, "best_val_cer": best_cer, "seconds": round(time.time() - t0, 1)}
    return ndt, ctc_head, info


def fit_era_ortho_adapter(
    label: str,
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    target_train_rows: list[dict],
    target_val_rows: list[dict],
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 2e-3,
    l2_identity: float = 1e-4,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict]:
    """Freeze `frozen_ndt` + `frozen_head` completely; learn ONE SO(256) OrthogonalDayAdapter on `target_train_rows`."""
    t0 = time.time()
    prev_ndt_grad = [p.requires_grad for p in frozen_ndt.parameters()]
    prev_head_grad = [p.requires_grad for p in frozen_head.parameters()]
    orig_smooth = frozen_ndt.encoder.smooth_and_noise

    for p in frozen_ndt.parameters():
        p.requires_grad_(False)
    for p in frozen_head.parameters():
        p.requires_grad_(False)

    # Install a 1-day pre-ReadIn OrthogonalDayAdapter right after PadMaskedSmoothing
    adapter = day_adapter.OrthogonalDayAdapter(num_days=1, dim=256, scale_mode="channel", l2_identity=l2_identity).to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, math.ceil(len(target_train_rows) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    rng = random.Random(seed)
    best_cer = float("inf")
    best_ep = 0
    best_state = None

    try:
        for ep in range(1, epochs + 1):
            frozen_ndt.eval()
            frozen_head.eval()
            adapter.train()
            order = list(range(len(target_train_rows)))
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch_rows = [target_train_rows[j] for j in order[i : i + batch_size]]
                b = s1.collate_ctc(batch_rows, tok, dataset_idx, device)
                d0 = torch.zeros_like(b["day_idx"])
                with adapter.using(d0):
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
                loss = _ctc_loss_safe(
                    log_probs.index_select(0, idx), b["targets"].index_select(0, idx),
                    in_lens.index_select(0, idx), tgt_lens.index_select(0, idx),
                ) + adapter.reg_loss()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
                opt.step()
                sched.step()

            if ep % 10 == 0 or ep == epochs:
                res = eval_ctc(
                    target_val_rows, frozen_ndt, frozen_head, tok, dataset_idx, device,
                    batch_size=batch_size, input_transform=adapter,
                )
                if res["cer"] < best_cer:
                    best_cer = res["cer"]
                    best_ep = ep
                    raw = adapter.skew_raw[0].detach().float().cpu().numpy()
                    skew = raw - raw.T
                    best_state = {
                        "skew": skew.astype(np.float64),
                        "shift": adapter.shift[0].detach().float().cpu().numpy().astype(np.float64),
                        "log_scale": adapter.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
                    }
                if ep % 20 == 0 or ep == epochs:
                    say(f"[{label}] ep {ep:3d}/{epochs} | val CER={res['cer']*100:.2f}% WER={res['wer']*100:.2f}% "
                        f"(best {best_cer*100:.2f}% @ep{best_ep}, {time.time()-t0:.0f}s)")
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
        for p, g in zip(frozen_ndt.parameters(), prev_ndt_grad):
            p.requires_grad_(g)
        for p, g in zip(frozen_head.parameters(), prev_head_grad):
            p.requires_grad_(g)

    assert best_state is not None
    info = {
        "best_epoch": best_ep,
        "best_val_cer": best_cer,
        "geodesic_angle_fro": float(np.linalg.norm(best_state["skew"], "fro")),
        "shift_l2": float(np.linalg.norm(best_state["shift"])),
        "log_scale_l2": float(np.linalg.norm(best_state["log_scale"])),
        "seconds": round(time.time() - t0, 1),
    }
    return best_state, info


def eval_with_params(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    rows: list[dict],
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    skew: np.ndarray,
    shift: np.ndarray,
    log_scale: np.ndarray,
) -> dict:
    """Evaluate `frozen_ndt` + `frozen_head` on `rows` with exact (skew, shift, log_scale) adapter parameters."""
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter = day_adapter.OrthogonalDayAdapter(num_days=1, dim=skew.shape[0], scale_mode="channel", l2_identity=0.0).to(device)
    with torch.no_grad():
        adapter.skew_raw[0].copy_(torch.from_numpy(0.5 * skew).float().to(device))
        adapter.shift[0].copy_(torch.from_numpy(shift).float().to(device))
        adapter.log_scale[0].copy_(torch.from_numpy(log_scale).float().to(device))
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)
    try:
        return eval_ctc(rows, frozen_ndt, frozen_head, tok, dataset_idx, device, batch_size=64, input_transform=adapter)
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth


@torch.no_grad()
def extract_encoder_latents(
    rows: list[dict],
    ndt: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Extract valid 384-d encoder output frames for every trial in `rows`."""
    ndt.eval()
    out = []
    for i in range(0, len(rows), batch_size):
        b = s1.collate_ctc(rows[i : i + batch_size], tok, dataset_idx, device)
        h, m, *_ = ndt.encoder(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False)
        lens = m.sum(dim=1).cpu().tolist()
        h_cpu = h.float().cpu().numpy()
        for seq, L in zip(h_cpu, lens):
            out.append(seq[: int(L)])
    return out


@torch.no_grad()
def decode_mapped_latents(
    donor_latents: list[np.ndarray],
    refs: list[str],
    recip_head: nn.Module,
    tok,
    device: torch.device,
    *,
    R: np.ndarray | None = None,
    mu_x: np.ndarray | None = None,
    mu_y: np.ndarray | None = None,
    scale: float = 1.0,
) -> dict:
    """Decode donor 384-d encoder latents through recipient CTC head after optional SO(384) map."""
    recip_head.eval()
    hyps = []
    for h in donor_latents:
        if R is not None:
            hm = scale * ((h.astype(np.float64) - mu_x) @ R) + mu_y
        else:
            hm = h
        t = torch.from_numpy(hm.astype(np.float32)).to(device).unsqueeze(0)
        lp = F.log_softmax(recip_head(t).float(), dim=-1)
        hyps.extend(subword_ctc.greedy_ctc_decode(lp, torch.tensor([hm.shape[0]], dtype=torch.long), tok))
    return subword_ctc.score_ctc_predictions(refs, hyps)


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/t12_b2t24_cache.h5")
    ap.add_argument("--init", type=Path, default=ROOT / "checkpoints/ssl_human/BEST_core")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--adapt-epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adapt-lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=ROOT / "results/mechinterp/phase2/longitudinal_geodesic")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = load_cache(args.cache)
    ds.pop("test", None)  # BIT-test is strictly locked and never touched
    eras, era_meta = split_three_eras(ds)
    alpha_cal = era_meta["calendar"]["alpha_interp"]
    beta_cal = era_meta["calendar"]["beta_extrap"]

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX["willett_2023_text"])

    say(f"Device={device} | T12 3-era split: E1={era_meta[1]['start_date']}..{era_meta[1]['end_date']} ({era_meta[1]['n_train']} tr/{era_meta[1]['n_val']} va) | "
        f"E2={era_meta[2]['start_date']}..{era_meta[2]['end_date']} ({era_meta[2]['n_train']} tr/{era_meta[2]['n_val']} va) | "
        f"E3={era_meta[3]['start_date']}..{era_meta[3]['end_date']} ({era_meta[3]['n_train']} tr/{era_meta[3]['n_val']} va)")
    say(f"Calendar ratios: dt12={era_meta['calendar']['dt_12_days']}d, dt23={era_meta['calendar']['dt_23_days']}d -> alpha_interp={alpha_cal:.3f}, beta_extrap={beta_cal:.3f}")

    summary: dict = {
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "adapt_epochs": args.adapt_epochs,
        "era_meta": era_meta,
        "part_a": {},
        "part_b": {},
    }

    # ---------------- Part A: Frozen Era-1 M1 + SO(256) input drift calibration ----------------
    say("=== PART A: Fixed Era-1 encoder M1 + SO(256) electrode-space drift ===")
    m1_ndt, m1_head, m1_info = train_era_encoder(
        "M1(Era1)", eras[1]["train"], eras[1]["val"], args.init, tok, dataset_idx, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )
    raw_drift = {}
    for e in (1, 2, 3):
        raw_drift[f"era{e}"] = eval_ctc(eras[e]["val"], m1_ndt, m1_head, tok, dataset_idx, device)
        say(f"M1 unadapted on Era {e} val: CER={raw_drift[f'era{e}']['cer']*100:.2f}% WER={raw_drift[f'era{e}']['wer']*100:.2f}%")

    ad12, ad12_info = fit_era_ortho_adapter(
        "Q_1->2", m1_ndt, m1_head, eras[2]["train"], eras[2]["val"], tok, dataset_idx, device,
        epochs=args.adapt_epochs, batch_size=args.batch_size, lr=args.adapt_lr, seed=args.seed,
    )
    ad13, ad13_info = fit_era_ortho_adapter(
        "Q_1->3", m1_ndt, m1_head, eras[3]["train"], eras[3]["val"], tok, dataset_idx, device,
        epochs=args.adapt_epochs, batch_size=args.batch_size, lr=args.adapt_lr, seed=args.seed,
    )

    # Lie-algebra geometry between Q_{1->2} and Q_{1->3}
    Q12 = so_exp(ad12["skew"])
    Q13 = so_exp(ad13["skew"])
    Omega12 = ad12["skew"]
    Omega13 = ad13["skew"]
    Omega23 = so_log(Q12.T @ Q13)

    geom_a = {
        "angle_12_fro": float(np.linalg.norm(Omega12, "fro")),
        "angle_23_fro": float(np.linalg.norm(Omega23, "fro")),
        "angle_13_fro": float(np.linalg.norm(Omega13, "fro")),
        "lie_cos_12_vs_23": lie_cosine(Omega12, Omega23),
        "lie_cos_12_vs_13": lie_cosine(Omega12, Omega13),
        "lie_cos_23_vs_13": lie_cosine(Omega23, Omega13),
        "shift_cos_12_vs_23": lie_cosine(ad12["shift"], ad13["shift"] - ad12["shift"]),
        "shift_cos_12_vs_13": lie_cosine(ad12["shift"], ad13["shift"]),
        "scale_cos_12_vs_23": lie_cosine(ad12["log_scale"], ad13["log_scale"] - ad12["log_scale"]),
        "scale_cos_12_vs_13": lie_cosine(ad12["log_scale"], ad13["log_scale"]),
        "triangle_ratio_13_over_12plus23": float(
            np.linalg.norm(Omega13, "fro") / max(1e-12, np.linalg.norm(Omega12, "fro") + np.linalg.norm(Omega23, "fro"))
        ),
    }
    say(f"Part A SO(256) geometry: angles 12={geom_a['angle_12_fro']:.2f}, 23={geom_a['angle_23_fro']:.2f}, "
        f"13={geom_a['angle_13_fro']:.2f} | cos(12,23)={geom_a['lie_cos_12_vs_23']:.3f} | "
        f"cos(12,13)={geom_a['lie_cos_12_vs_13']:.3f} | triangle_ratio={geom_a['triangle_ratio_13_over_12plus23']:.3f}")

    # Hypothesis 1 (Interpolation): Q_{1->3}^alpha evaluated zero-shot on Era 2 val
    zeros_vec = np.zeros(256, dtype=np.float64)
    zeros_mat = np.zeros((256, 256), dtype=np.float64)
    interp_a = {}
    for name, a_val, mode in [
        ("raw_era1 (a=0.00)", 0.0, "full"),
        ("interp_full (a=0.25)", 0.25, "full"),
        ("interp_full (a=0.50)", 0.50, "full"),
        (f"interp_full (a_cal={alpha_cal:.2f})", alpha_cal, "full"),
        ("interp_full (a=0.75)", 0.75, "full"),
        ("full_1to3 (a=1.00)", 1.00, "full"),
        ("interp_rot_only (a=0.50)", 0.50, "rot_only"),
        ("interp_shift_scale_only (a=0.50)", 0.50, "shift_scale_only"),
    ]:
        sk = zeros_mat if mode == "shift_scale_only" else a_val * Omega13
        sh = zeros_vec if mode == "rot_only" else a_val * ad13["shift"]
        sc = zeros_vec if mode == "rot_only" else a_val * ad13["log_scale"]
        interp_a[name] = eval_with_params(m1_ndt, m1_head, eras[2]["val"], tok, dataset_idx, device,
                                          skew=sk, shift=sh, log_scale=sc)
    interp_a["random_ortho_same_angle (a=0.50)"] = eval_with_params(
        m1_ndt, m1_head, eras[2]["val"], tok, dataset_idx, device,
        skew=random_so_like(0.5 * Omega13, seed=101), shift=zeros_vec, log_scale=zeros_vec,
    )
    interp_a["oracle_1to2"] = eval_with_params(
        m1_ndt, m1_head, eras[2]["val"], tok, dataset_idx, device,
        skew=Omega12, shift=ad12["shift"], log_scale=ad12["log_scale"],
    )

    # Hypothesis 2 (Extrapolation): Q_{1->2}^gamma evaluated zero-shot on Era 3 val
    extrap_a = {}
    for name, g_val, mode in [
        ("raw_era1 (g=0.00)", 0.0, "full"),
        ("hold_era2 (g=1.00)", 1.0, "full"),
        ("extrap_full (g=1.25)", 1.25, "full"),
        ("extrap_full (g=1.50)", 1.50, "full"),
        (f"extrap_full (g_cal={1+beta_cal:.2f})", 1.0 + beta_cal, "full"),
        ("extrap_full (g=2.00)", 2.00, "full"),
        ("extrap_rot_only (g=1.50)", 1.50, "rot_only"),
        ("extrap_rot_only (g=2.00)", 2.00, "rot_only"),
        ("extrap_shift_scale_only (g=2.00)", 2.00, "shift_scale_only"),
    ]:
        sk = Omega12 if mode == "shift_scale_only" else g_val * Omega12
        sh = ad12["shift"] if mode == "rot_only" else g_val * ad12["shift"]
        sc = ad12["log_scale"] if mode == "rot_only" else g_val * ad12["log_scale"]
        extrap_a[name] = eval_with_params(m1_ndt, m1_head, eras[3]["val"], tok, dataset_idx, device,
                                          skew=sk, shift=sh, log_scale=sc)
    extrap_a["random_ortho_same_angle (g=2.00)"] = eval_with_params(
        m1_ndt, m1_head, eras[3]["val"], tok, dataset_idx, device,
        skew=random_so_like(2.0 * Omega12, seed=202), shift=ad12["shift"], log_scale=ad12["log_scale"],
    )
    extrap_a["oracle_1to3"] = eval_with_params(
        m1_ndt, m1_head, eras[3]["val"], tok, dataset_idx, device,
        skew=Omega13, shift=ad13["shift"], log_scale=ad13["log_scale"],
    )

    summary["part_a"] = {
        "m1_train": m1_info,
        "raw_drift": raw_drift,
        "adapt_1to2": ad12_info,
        "adapt_1to3": ad13_info,
        "geometry": geom_a,
        "interp_on_era2": interp_a,
        "extrap_on_era3": extrap_a,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------- Part B: 3 Separate Era Models M1, M2, M3 (anchored to BEST_core) ----------------
    say("=== PART B: 3 independent era models M1, M2, M3 (SO(384) latent Procrustes) ===")
    m2_ndt, m2_head, m2_info = train_era_encoder(
        "M2(Era2)", eras[2]["train"], eras[2]["val"], args.init, tok, dataset_idx, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )
    m3_ndt, m3_head, m3_info = train_era_encoder(
        "M3(Era3)", eras[3]["train"], eras[3]["val"], args.init, tok, dataset_idx, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )

    # Era-stratified disjoint split of val trials: even trials fit Procrustes anchors, odd trials evaluate causally
    fit_rows, eval_rows = [], []
    for e in (1, 2, 3):
        fit_rows.extend(eras[e]["val"][0::2])
        eval_rows.extend(eras[e]["val"][1::2])
    eval_refs = [r["sentence"] for r in eval_rows]

    H_fit = {
        1: np.concatenate(extract_encoder_latents(fit_rows, m1_ndt, tok, dataset_idx, device), axis=0),
        2: np.concatenate(extract_encoder_latents(fit_rows, m2_ndt, tok, dataset_idx, device), axis=0),
        3: np.concatenate(extract_encoder_latents(fit_rows, m3_ndt, tok, dataset_idx, device), axis=0),
    }
    H_ev = {
        1: extract_encoder_latents(eval_rows, m1_ndt, tok, dataset_idx, device),
        2: extract_encoder_latents(eval_rows, m2_ndt, tok, dataset_idx, device),
        3: extract_encoder_latents(eval_rows, m3_ndt, tok, dataset_idx, device),
    }

    R12, mu1_12, mu2_12, s12 = fit_special_orthogonal_procrustes(H_fit[1], H_fit[2])
    R23, mu2_23, mu3_23, s23 = fit_special_orthogonal_procrustes(H_fit[2], H_fit[3])
    R13, mu1_13, mu3_13, s13 = fit_special_orthogonal_procrustes(H_fit[1], H_fit[3])

    W12 = so_log(R12)
    W23 = so_log(R23)
    W13 = so_log(R13)
    # Composed rotation R12 @ R23 vs direct R13
    R12_then_23 = R12 @ R23
    geom_b = {
        "angle_12_fro": float(np.linalg.norm(W12, "fro")),
        "angle_23_fro": float(np.linalg.norm(W23, "fro")),
        "angle_13_fro": float(np.linalg.norm(W13, "fro")),
        "lie_cos_12_vs_23": lie_cosine(W12, W23),
        "lie_cos_12_vs_13": lie_cosine(W12, W13),
        "lie_cos_23_vs_13": lie_cosine(W23, W13),
        "composition_err_fro": float(np.linalg.norm(so_log(R12_then_23.T @ R13), "fro")),
        "triangle_ratio_13_over_12plus23": float(
            np.linalg.norm(W13, "fro") / max(1e-12, np.linalg.norm(W12, "fro") + np.linalg.norm(W23, "fro"))
        ),
    }
    say(f"Part B SO(384) geometry: angles 12={geom_b['angle_12_fro']:.2f}, 23={geom_b['angle_23_fro']:.2f}, "
        f"13={geom_b['angle_13_fro']:.2f} | cos(12,23)={geom_b['lie_cos_12_vs_23']:.3f} | "
        f"cos(12,13)={geom_b['lie_cos_12_vs_13']:.3f} | triangle_ratio={geom_b['triangle_ratio_13_over_12plus23']:.3f}")

    # Causal decoding in latent space:
    # (1) M1 -> M2 interpolation via R13^alpha
    mu_m1, mu_m2, mu_m3 = H_fit[1].mean(0), H_fit[2].mean(0), H_fit[3].mean(0)
    mu_interp_half = 0.5 * (mu_m1 + mu_m3)
    s_interp_half = float(s13 ** 0.5)
    b_interp = {
        "own_M2": decode_mapped_latents(H_ev[2], eval_refs, m2_head, tok, device),
        "raw (M1 -> M2)": decode_mapped_latents(H_ev[1], eval_refs, m2_head, tok, device),
        "geodesic_half R13^0.5 (M1 -> M2)": decode_mapped_latents(
            H_ev[1], eval_refs, m2_head, tok, device, R=so_power(R13, 0.5), mu_x=mu_m1, mu_y=mu_interp_half, scale=s_interp_half
        ),
        f"geodesic_cal R13^{alpha_cal:.2f} (M1 -> M2)": decode_mapped_latents(
            H_ev[1], eval_refs, m2_head, tok, device,
            R=so_power(R13, alpha_cal), mu_x=mu_m1, mu_y=(1 - alpha_cal) * mu_m1 + alpha_cal * mu_m3, scale=float(s13 ** alpha_cal)
        ),
        "full R13 (M1 -> M2)": decode_mapped_latents(
            H_ev[1], eval_refs, m2_head, tok, device, R=R13, mu_x=mu_m1, mu_y=mu_m3, scale=s13
        ),
        "oracle R12 (M1 -> M2)": decode_mapped_latents(
            H_ev[1], eval_refs, m2_head, tok, device, R=R12, mu_x=mu1_12, mu_y=mu2_12, scale=s12
        ),
    }

    # (2) M2 -> M3 extrapolation applying R12 onto M2
    mu_extrap = mu_m2 + (mu_m2 - mu_m1)
    b_extrap = {
        "own_M3": decode_mapped_latents(H_ev[3], eval_refs, m3_head, tok, device),
        "raw (M2 -> M3)": decode_mapped_latents(H_ev[2], eval_refs, m3_head, tok, device),
        "extrap R12 (M2 -> M3)": decode_mapped_latents(
            H_ev[2], eval_refs, m3_head, tok, device, R=R12, mu_x=mu_m2, mu_y=mu_extrap, scale=s12
        ),
        f"extrap R12^{beta_cal:.2f} (M2 -> M3)": decode_mapped_latents(
            H_ev[2], eval_refs, m3_head, tok, device,
            R=so_power(R12, beta_cal), mu_x=mu_m2, mu_y=mu_m2 + beta_cal * (mu_m2 - mu_m1), scale=float(s12 ** beta_cal)
        ),
        "extrap_rot_only R12 (M2 -> M3)": decode_mapped_latents(
            H_ev[2], eval_refs, m3_head, tok, device, R=R12, mu_x=mu_m2, mu_y=mu_m2, scale=1.0
        ),
        "oracle R23 (M2 -> M3)": decode_mapped_latents(
            H_ev[2], eval_refs, m3_head, tok, device, R=R23, mu_x=mu2_23, mu_y=mu3_23, scale=s23
        ),
    }

    summary["part_b"] = {
        "m2_train": m2_info,
        "m3_train": m3_info,
        "geometry": geom_b,
        "interp_M1_to_M2": b_interp,
        "extrap_M2_to_M3": b_extrap,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write markdown report
    lines = [
        "# Longitudinal Geodesic Drift on SO(D): 3-Era Interpolation & Extrapolation (T12)",
        "",
        f"T12 (`willett_2023_text`, 24 sessions across 119 days, `2022-04-28` -> `2022-08-25`; BIT-test locked):",
        f"- **Era 1:** days 0–7 (`{era_meta[1]['start_date']}`..`{era_meta[1]['end_date']}`, {era_meta[1]['n_train']} tr / {era_meta[1]['n_val']} va)",
        f"- **Era 2:** days 8–15 (`{era_meta[2]['start_date']}`..`{era_meta[2]['end_date']}`, {era_meta[2]['n_train']} tr / {era_meta[2]['n_val']} va; +{era_meta['calendar']['dt_12_days']}d)",
        f"- **Era 3:** days 16–23 (`{era_meta[3]['start_date']}`..`{era_meta[3]['end_date']}`, {era_meta[3]['n_train']} tr / {era_meta[3]['n_val']} va; +{era_meta['calendar']['dt_23_days']}d)",
        f"- Calendar ratios: `alpha_interp = {alpha_cal:.3f}`, `beta_extrap = {beta_cal:.3f}`",
        "",
        "## Part A — Electrode-Space SO(256) Drift on Frozen Era-1 Encoder (`M1`)",
        "",
        f"**Unadapted M1 drift:** Era 1 CER `{raw_drift['era1']['cer']*100:.2f}%` (WER `{raw_drift['era1']['wer']*100:.2f}%`) -> "
        f"Era 2 CER `{raw_drift['era2']['cer']*100:.2f}%` (`{raw_drift['era2']['wer']*100:.2f}%`) -> "
        f"Era 3 CER `{raw_drift['era3']['cer']*100:.2f}%` (`{raw_drift['era3']['wer']*100:.2f}%`).",
        "",
        f"**Lie-algebra geometry (`so(256)`):** `||log Q12||_F = {geom_a['angle_12_fro']:.2f}`, `||log Q23||_F = {geom_a['angle_23_fro']:.2f}`, "
        f"`||log Q13||_F = {geom_a['angle_13_fro']:.2f}` | `cos(log Q12, log Q23) = {geom_a['lie_cos_12_vs_23']:+.3f}` | "
        f"`cos(log Q12, log Q13) = {geom_a['lie_cos_12_vs_13']:+.3f}` | `shift cos(12,23) = {geom_a['shift_cos_12_vs_23']:+.3f}` | "
        f"`scale cos(12,23) = {geom_a['scale_cos_12_vs_23']:+.3f}`.",
        "",
        "### A1. Geodesic Interpolation on Era 2 val (`Q_{1->3}^alpha`, zero-shot)",
        "",
        "| Method | Era 2 Val CER | Era 2 Val WER |",
        "|---|---:|---:|",
    ]
    for k, v in interp_a.items():
        lines.append(f"| {k} | {v['cer']*100:.2f}% | {v['wer']*100:.2f}% |")
    lines += [
        "",
        "### A2. Geodesic Extrapolation on Unseen Future Era 3 val (`Q_{1->2}^gamma`, zero-shot)",
        "",
        "| Method | Era 3 Val CER | Era 3 Val WER |",
        "|---|---:|---:|",
    ]
    for k, v in extrap_a.items():
        lines.append(f"| {k} | {v['cer']*100:.2f}% | {v['wer']*100:.2f}% |")
    lines += [
        "",
        "## Part B — 3 Separate Era Models (`M1`, `M2`, `M3` anchored to `BEST_core`, SO(384) Latents)",
        "",
        f"**Lie-algebra geometry (`so(384)`):** `||log R12||_F = {geom_b['angle_12_fro']:.2f}`, `||log R23||_F = {geom_b['angle_23_fro']:.2f}`, "
        f"`||log R13||_F = {geom_b['angle_13_fro']:.2f}` | `cos(log R12, log R23) = {geom_b['lie_cos_12_vs_23']:+.3f}` | "
        f"`cos(log R12, log R13) = {geom_b['lie_cos_12_vs_13']:+.3f}` | `triangle ratio = {geom_b['triangle_ratio_13_over_12plus23']:.3f}`.",
        "",
        "### B1. Latent Interpolation (`M1 -> M2` via `R_{1->3}^alpha`)",
        "",
        "| Method | Val CER | Val WER |",
        "|---|---:|---:|",
    ]
    for k, v in b_interp.items():
        lines.append(f"| {k} | {v['cer']*100:.2f}% | {v['wer']*100:.2f}% |")
    lines += [
        "",
        "### B2. Latent Extrapolation (`M2 -> M3` applying `R_{1->2}` onto `M2`)",
        "",
        "| Method | Val CER | Val WER |",
        "|---|---:|---:|",
    ]
    for k, v in b_extrap.items():
        lines.append(f"| {k} | {v['cer']*100:.2f}% | {v['wer']*100:.2f}% |")

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

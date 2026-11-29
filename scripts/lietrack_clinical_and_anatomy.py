#!/usr/bin/env python
"""Clinical-WER LM-Rescored LieTrack, Zero-Label LLM-Guided Traversal, and T15 4-Area Anatomical Plasticity Dissection.

Runs three reviewer-proof experiments on cached T15 (512-ch, 45 sessions / 20 months) checkpoints:
  Pillar 1 — Anatomical Plasticity & Causal Cortical-Locality Dissection (v6v / a4 / 55b / d6v x TX / SBP):
    - 4x4 cortical-area rotational coupling matrix + 5 biophysical compartments (incl. same-wire TX<->SBP!)
    - Causal block-diagonal SO(D) intervention:
        Full SO(512) vs Anatomical 4xSO(128) vs Shuffled 4xSO(128)
        vs Modality-Split 2xSO(256) vs Shuffled 2xSO(256) vs Shift+Scale Only
  Pillar 2 — Clinical-Grade Open-Vocab LM-Beam WER Evaluation (Qwen2.5-0.5B, tuned strictly on past d0..29 val):
    - Re-evaluates M0 (d0..9), Past Manifold (d0..29), Hold d29, Full SO(512) Oracle, Fixed Lie Ceiling,
      and Rolling Supervised N in {3, 5, 10, 20, 50} (Fixed Lie, LieTrack, Full SO, B2T Affine, Random Null)
      reporting BOTH Greedy CER/WER and Clinical LM-Beam WER/CER across All / Near (d30..38) / Far (d39..44).
  Pillar 3 — Zero-Label (N=0) LLM-Guided LieTrack Continual Self-Recalibration across unseen d30..44:
    - 2-round EM using ONLY unlabeled spikes from train_by_day[d] (ground-truth strings stripped!),
      comparing LM-Guided LieTrack vs LM-Guided Fixed Lie vs Greedy LieTrack (no-LM ablation)
      vs LM-Guided Full SO(512) vs LM-Guided B2T Affine vs LM-Guided Random Null.
"""

from __future__ import annotations

import argparse
import contextlib
import json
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

import lietrack_t15_bench as ltb  # noqa: E402
import longitudinal_drift_traversal as ldt  # noqa: E402
import longitudinal_geodesic_drift as lgd  # noqa: E402
import shared_lie_manifold as slm  # noqa: E402
import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import ctc_lm_decoder, day_adapter, subword_ctc  # noqa: E402


def say(msg: str) -> None:
    print(f"[clinical {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Pillar 1: T15 4-Area Anatomy & Causal Masked SO(D)

T15_AREAS = ("v6v", "a4", "55b", "d6v")


def t15_area_indices() -> dict[str, dict[str, np.ndarray]]:
    """Verified T15 channel map (NEJM B2T README & docs/EVAL_ABLATIONS.md):
      v6v: TX 0..63,   SBP 256..319
      a4:  TX 64..127, SBP 320..383
      55b: TX 128..191, SBP 384..447
      d6v: TX 192..255, SBP 448..511
    """
    out = {}
    for a_idx, name in enumerate(T15_AREAS):
        tx = np.arange(a_idx * 64, (a_idx + 1) * 64, dtype=np.int64)
        sbp = np.arange(256 + a_idx * 64, 256 + (a_idx + 1) * 64, dtype=np.int64)
        out[name] = {"tx": tx, "sbp": sbp, "all": np.concatenate([tx, sbp])}
    return out


def analyze_t15_anatomy_skew(skew: np.ndarray) -> dict:
    """Decompose skew-symmetric generator Omega in so(512) by cortical area (v6v/a4/55b/d6v) and modality (TX/SBP).

    Computes both raw Frobenius-squared energy fractions and pair-density enrichment ratios
    (energy_frac / pair_count_frac, where 1.0 = isotropic uniform across all 130,816 off-diagonal pairs).
    """
    if skew.shape != (512, 512):
        raise ValueError(f"Expected (512, 512) skew matrix, got {skew.shape}")
    s = 0.5 * (skew - skew.T)
    e2 = s * s
    # Zero diagonal explicitly (skew diagonal is 0, but safeguard)
    np.fill_diagonal(e2, 0.0)
    total_e2 = float(e2.sum())
    if total_e2 <= 1e-18:
        total_e2 = 1e-18
    total_pairs = 512 * 511  # ordered off-diagonal entries

    areas = t15_area_indices()

    # 4x4 cortical area coupling matrix (combining TX+SBP per area)
    area_energy = np.zeros((4, 4), dtype=np.float64)
    area_enrich = np.zeros((4, 4), dtype=np.float64)
    area_tx_energy = np.zeros((4, 4), dtype=np.float64)
    area_sbp_energy = np.zeros((4, 4), dtype=np.float64)
    for i, ai in enumerate(T15_AREAS):
        idx_i = areas[ai]["all"]
        tx_i, sbp_i = areas[ai]["tx"], areas[ai]["sbp"]
        for j, aj in enumerate(T15_AREAS):
            idx_j = areas[aj]["all"]
            tx_j, sbp_j = areas[aj]["tx"], areas[aj]["sbp"]
            block = e2[np.ix_(idx_i, idx_j)]
            efrac = float(block.sum()) / total_e2
            n_entries = (128 * 127) if i == j else (128 * 128)
            pfrac = n_entries / total_pairs
            area_energy[i, j] = efrac
            area_enrich[i, j] = efrac / pfrac
            area_tx_energy[i, j] = float(e2[np.ix_(tx_i, tx_j)].sum()) / total_e2
            area_sbp_energy[i, j] = float(e2[np.ix_(sbp_i, sbp_j)].sum()) / total_e2

    # 5+ biophysical compartments (mutually exclusive partition of all 512*511 ordered off-diagonal entries!)
    # 1. Same physical wire TX<->SBP (256 undirected = 512 ordered entries)
    wire_idx = np.arange(256, dtype=np.int64)
    same_wire_e = float(e2[wire_idx, wire_idx + 256].sum() + e2[wire_idx + 256, wire_idx].sum())
    same_wire_n = 512

    # 2..4 Intra-array compartments (summed across the 4 arrays)
    intra_tx_tx_e = 0.0
    intra_sbp_sbp_e = 0.0
    intra_tx_sbp_all_e = 0.0
    for a in T15_AREAS:
        tx_a, sbp_a = areas[a]["tx"], areas[a]["sbp"]
        intra_tx_tx_e += float(e2[np.ix_(tx_a, tx_a)].sum())
        intra_sbp_sbp_e += float(e2[np.ix_(sbp_a, sbp_a)].sum())
        intra_tx_sbp_all_e += float(e2[np.ix_(tx_a, sbp_a)].sum() + e2[np.ix_(sbp_a, tx_a)].sum())
    intra_tx_sbp_diff_e = max(0.0, intra_tx_sbp_all_e - same_wire_e)

    intra_tx_tx_n = 4 * 64 * 63
    intra_sbp_sbp_n = 4 * 64 * 63
    intra_tx_sbp_diff_n = 4 * (2 * 64 * 64) - same_wire_n

    # 5..7 Inter-array compartments
    tx_all = np.arange(256, dtype=np.int64)
    sbp_all = np.arange(256, 512, dtype=np.int64)
    total_tx_tx_e = float(e2[np.ix_(tx_all, tx_all)].sum())
    total_sbp_sbp_e = float(e2[np.ix_(sbp_all, sbp_all)].sum())
    total_tx_sbp_e = float(e2[np.ix_(tx_all, sbp_all)].sum() + e2[np.ix_(sbp_all, tx_all)].sum())

    inter_tx_tx_e = max(0.0, total_tx_tx_e - intra_tx_tx_e)
    inter_sbp_sbp_e = max(0.0, total_sbp_sbp_e - intra_sbp_sbp_e)
    inter_tx_sbp_e = max(0.0, total_tx_sbp_e - intra_tx_sbp_all_e)

    inter_tx_tx_n = 256 * 255 - intra_tx_tx_n
    inter_sbp_sbp_n = 256 * 255 - intra_sbp_sbp_n
    inter_tx_sbp_n = 2 * 256 * 256 - (4 * 2 * 64 * 64)

    def _comp(e: float, n: int) -> dict:
        ef = e / total_e2
        pf = n / total_pairs
        return {"energy_frac": round(ef, 5), "pair_frac": round(pf, 5), "enrichment": round(ef / pf, 3)}

    compartments = {
        "same_electrode_tx_sbp": _comp(same_wire_e, same_wire_n),
        "intra_array_tx_tx": _comp(intra_tx_tx_e, intra_tx_tx_n),
        "intra_array_sbp_sbp": _comp(intra_sbp_sbp_e, intra_sbp_sbp_n),
        "intra_array_tx_sbp_diff_wire": _comp(intra_tx_sbp_diff_e, intra_tx_sbp_diff_n),
        "inter_array_tx_tx": _comp(inter_tx_tx_e, inter_tx_tx_n),
        "inter_array_sbp_sbp": _comp(inter_sbp_sbp_e, inter_sbp_sbp_n),
        "inter_array_tx_sbp": _comp(inter_tx_sbp_e, inter_tx_sbp_n),
    }

    intra_total_e = (same_wire_e + intra_tx_tx_e + intra_sbp_sbp_e + intra_tx_sbp_diff_e) / total_e2
    intra_total_n = (same_wire_n + intra_tx_tx_n + intra_sbp_sbp_n + intra_tx_sbp_diff_n) / total_pairs
    inter_total_e = 1.0 - intra_total_e

    return {
        "fro_norm": round(float(np.linalg.norm(s, "fro")), 3),
        "intra_array_frac": round(intra_total_e, 5),
        "intra_array_enrichment": round(intra_total_e / intra_total_n, 3),
        "inter_array_frac": round(inter_total_e, 5),
        "tx_tx_frac": round(total_tx_tx_e / total_e2, 5),
        "sbp_sbp_frac": round(total_sbp_sbp_e / total_e2, 5),
        "tx_sbp_frac": round(total_tx_sbp_e / total_e2, 5),
        "areas": list(T15_AREAS),
        "area_energy_4x4": np.round(area_energy, 5).tolist(),
        "area_enrich_4x4": np.round(area_enrich, 3).tolist(),
        "area_tx_energy_4x4": np.round(area_tx_energy, 5).tolist(),
        "area_sbp_energy_4x4": np.round(area_sbp_energy, 5).tolist(),
        "compartments": compartments,
    }


def make_block_partition_mask(groups: Sequence[Sequence[int]], dim: int = 512) -> np.ndarray:
    """Create a symmetric binary (dim, dim) Lie-subalgebra mask allowing rotations strictly within each group."""
    mask = np.zeros((dim, dim), dtype=np.float32)
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        mask[np.ix_(idx, idx)] = 1.0
    np.fill_diagonal(mask, 0.0)
    return mask


def build_t15_causal_masks(seed: int = 42) -> dict[str, np.ndarray]:
    """Build exact Lie-subalgebra masks for the 6 causal anatomical/modality interventions on T15 (D=512)."""
    areas = t15_area_indices()
    rng = np.random.default_rng(seed)
    perm4 = rng.permutation(512)
    perm2 = rng.permutation(512)

    full = np.ones((512, 512), dtype=np.float32)
    np.fill_diagonal(full, 0.0)

    return {
        "full_so512": full,
        "anatomical_4x_so128": make_block_partition_mask([areas[a]["all"] for a in T15_AREAS], 512),
        "shuffled_4x_so128": make_block_partition_mask([perm4[i * 128 : (i + 1) * 128] for i in range(4)], 512),
        "modality_2x_so256": make_block_partition_mask([np.arange(0, 256), np.arange(256, 512)], 512),
        "shuffled_2x_so256": make_block_partition_mask([perm2[:256], perm2[256:]], 512),
        "shift_scale_only": np.zeros((512, 512), dtype=np.float32),
    }


class MaskedSOAdapter(nn.Module):
    """Per-day SO(D) adapter restricted to an exact Lie subalgebra via symmetric binary mask M:
         Omega = M * (raw - raw^T),  R = exp(Omega) in prod_k SO(|G_k|).
    """

    def __init__(self, mask: np.ndarray, l2_reg: float = 1e-3):
        super().__init__()
        dim = mask.shape[0]
        self.dim = dim
        self.l2_reg = float(l2_reg)
        self.register_buffer("mask", torch.from_numpy(mask).float())
        self.has_rot = bool(float(mask.sum()) > 0.0)
        if self.has_rot:
            self.skew_raw = nn.Parameter(torch.zeros(dim, dim))
        else:
            self.skew_raw = None
        self.shift = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(dim))

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def current_skew(self) -> torch.Tensor:
        if not self.has_rot or self.skew_raw is None:
            return torch.zeros((self.dim, self.dim), device=self.shift.device, dtype=torch.float32)
        return self.mask * (self.skew_raw - self.skew_raw.T)

    def reg_loss(self) -> torch.Tensor:
        loss = self.l2_reg * ((self.shift ** 2).mean() + (self.log_scale ** 2).mean())
        if self.has_rot:
            sk = self.current_skew()
            loss = loss + self.l2_reg * (sk ** 2).mean()
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        scale = self.log_scale.clamp(-2.0, 2.0).exp()
        y = x.float() - self.shift.view(1, 1, -1)
        if self.has_rot:
            sk = self.current_skew()
            rot = torch.matrix_exp(sk.cpu()).to(sk.device) if sk.device.type == "mps" else torch.matrix_exp(sk)
            y = torch.matmul(y, rot)
        return (scale.view(1, 1, -1) * y).to(orig_dtype)


# ---------------------------------------------------------------- Decoding & Dual (Greedy + Clinical LM-Beam) Eval

@torch.no_grad()
def collect_ctc_log_probs(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    rows: list[dict],
    adapter: nn.Module,
    tok: subword_ctc.CharTokenizer,
    dataset_idx: int,
    device: torch.device,
    *,
    batch_size: int = 32,
) -> tuple[list[np.ndarray], list[str]]:
    """Run frozen NDT + adapter over `rows`, returning per-trial `(T_i, V)` float32 log-probs and reference strings."""
    use_bf16 = device.type == "cuda"
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    ad = adapter.to(device).eval()
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, ad)
    lp_list: list[np.ndarray] = []
    refs: list[str] = []
    try:
        for i in range(0, len(rows), batch_size):
            b = s1.collate_ctc(rows[i : i + batch_size], tok, dataset_idx, device)
            d0 = torch.zeros_like(b["day_idx"])
            with ad.using(d0), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h, m, *_ = frozen_ndt.encoder(
                    b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"], force_mask=False
                )
                lp = F.log_softmax(frozen_head(h).float(), dim=-1)
            lens = m.sum(dim=1).to(torch.long).cpu().tolist()
            lp_np = lp.cpu().numpy()
            for row_lp, length in zip(lp_np, lens):
                lp_list.append(row_lp[: int(length)].astype(np.float32, copy=True))
            refs.extend(b["sentences"])
    finally:
        frozen_ndt.encoder.smooth_and_noise = orig_smooth
    return lp_list, refs


def eval_adapters_dual(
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
) -> dict:
    """Evaluate per-day adapters with BOTH greedy CTC and open-vocab LM-Beam decoding, split by All / Near / Far."""
    all_lps: list[np.ndarray] = []
    all_refs: list[str] = []
    trial_days: list[int] = []

    for d in days:
        rows_d = val_by_day.get(d, [])
        if not rows_d:
            continue
        lps_d, refs_d = collect_ctc_log_probs(
            frozen_ndt, frozen_head, rows_d, adapters_by_day[d], tok, dataset_idx, device
        )
        all_lps.extend(lps_d)
        all_refs.extend(refs_d)
        trial_days.extend([d] * len(refs_d))

    # Greedy decode
    greedy_hyps: list[str] = []
    for lp in all_lps:
        best = lp.argmax(axis=-1).tolist()
        collapsed, prev = [], subword_ctc.BLANK_ID
        for t_id in best:
            if t_id != subword_ctc.BLANK_ID and t_id != prev:
                collapsed.append(t_id)
            prev = t_id
        greedy_hyps.append(tok.decode(collapsed))

    # LM-Beam decode
    if lm_scorer is not None:
        beam_res = ctc_lm_decoder.decode_log_probs_in_chunks(
            all_lps, tok, lm_scorer, chunk_size=32, beam_width=beam_width, alpha=alpha, beta=beta
        )
        lm_hyps = [r.text for r in beam_res]
    else:
        lm_hyps = greedy_hyps

    def _subset_score(mask_fn) -> dict | None:
        idx = [i for i, d in enumerate(trial_days) if mask_fn(d)]
        if not idx:
            return None
        r_sub = [all_refs[i] for i in idx]
        g_sub = [greedy_hyps[i] for i in idx]
        l_sub = [lm_hyps[i] for i in idx]
        gs = subword_ctc.score_ctc_predictions(r_sub, g_sub)
        ls = subword_ctc.score_ctc_predictions(r_sub, l_sub)
        return {
            "n_trials": len(idx),
            "greedy_cer": round(gs["cer"], 4),
            "greedy_wer": round(gs["wer"], 4),
            "lm_cer": round(ls["cer"], 4),
            "lm_wer": round(ls["wer"], 4),
        }

    return {
        "all": _subset_score(lambda _d: True),
        "near": _subset_score(lambda d: d < near_split_day),
        "far": _subset_score(lambda d: d >= near_split_day),
        "samples": [
            {"day": trial_days[i], "ref": all_refs[i], "greedy": greedy_hyps[i], "lm": lm_hyps[i]}
            for i in range(min(8, len(all_refs)))
        ],
    }


def static_param_adapter(sk: np.ndarray, sh: np.ndarray, sc: np.ndarray) -> nn.Module:
    """Wrap fixed (skew, shift, scale) numpy arrays in a lightweight zero-rank LieTrackAdapter for evaluation."""
    dim = sk.shape[0]
    return ltb.LieTrackAdapter(
        sk, sh, sc,
        np.zeros((0, dim, dim), dtype=np.float64),
        np.zeros((0, dim), dtype=np.float64),
        np.zeros((0, dim), dtype=np.float64),
        use_residual=False,
    )


# ---------------------------------------------------------------- Pillar 3: Zero-Label LM-Guided Pseudo-Labeling

def select_confident_pseudo_rows(
    unlabeled_rows: Sequence[dict],
    beam_results: Sequence[ctc_lm_decoder.BeamResult],
    *,
    keep_frac: float = 0.65,
    min_words: int = 2,
    min_chars: int = 6,
    min_keep: int = 12,
    use_lm_score: bool = True,
) -> list[dict]:
    """Filter and rank unlabeled spike trials by decoder confidence, returning new pseudo-labeled row dicts.

    NEVER reads any ground-truth `sentence` from `unlabeled_rows` — only replaces `sentence` with decoded text.
    """
    candidates = []
    for row, res in zip(unlabeled_rows, beam_results):
        txt = subword_ctc.clean_for_ctc(res.text)
        n_w = len(txt.split()) if txt else 0
        if n_w < min_words or len(txt) < min_chars:
            continue
        # Composite confidence: higher is cleaner/more confident
        if use_lm_score:
            conf = -res.lm_nll_per_word + 2.0 * res.beam_posterior
        else:
            conf = res.ctc_score / max(1, len(txt))
        candidates.append((conf, txt, row))

    if not candidates:
        return []
    candidates.sort(key=lambda x: x[0], reverse=True)
    k = max(min(min_keep, len(candidates)), int(round(len(candidates) * keep_frac)))
    out = []
    for _conf, txt, row in candidates[:k]:
        # Copy row without carrying ground-truth sentence
        new_row = {k_r: v_r for k_r, v_r in row.items() if k_r != "sentence"}
        new_row["sentence"] = txt
        out.append(new_row)
    return out


def decode_unlabeled_for_pseudo(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    unlabeled_rows: list[dict],
    adapter: nn.Module,
    tok: subword_ctc.CharTokenizer,
    dataset_idx: int,
    device: torch.device,
    lm_scorer: ctc_lm_decoder.LMScorer | None,
    *,
    alpha: float,
    beta: float,
    beam_width: int = 16,
    use_lm: bool = True,
) -> list[ctc_lm_decoder.BeamResult]:
    # Explicitly strip ground-truth sentence before feeding to collate_ctc
    stripped = [{k: v for k, v in r.items() if k != "sentence"} | {"sentence": ""} for r in unlabeled_rows]
    lps, _ = collect_ctc_log_probs(frozen_ndt, frozen_head, stripped, adapter, tok, dataset_idx, device)
    if use_lm and lm_scorer is not None:
        return ctc_lm_decoder.decode_log_probs_in_chunks(
            lps, tok, lm_scorer, chunk_size=32, beam_width=beam_width, alpha=alpha, beta=beta
        )
    # Greedy ablation (no LM)
    out = []
    for lp in lps:
        best = lp.argmax(axis=-1)
        score = float(lp[np.arange(len(best)), best].sum())
        collapsed, prev = [], subword_ctc.BLANK_ID
        for t_id in best.tolist():
            if t_id != subword_ctc.BLANK_ID and t_id != prev:
                collapsed.append(t_id)
            prev = t_id
        txt = tok.decode(collapsed)
        nw = len(txt.split()) if txt else 0
        out.append(ctc_lm_decoder.BeamResult(txt, score, score, 0.0, 1.0, 99.0, nw, [(txt, score)]))
    return out


# ---------------------------------------------------------------- Main Orchestration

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
    ap.add_argument("--zero-label-pool", type=int, default=160, help="Max unlabeled train trials per future day for N=0 EM")
    ap.add_argument("--causal-steps", type=int, default=100, help="Optimization steps per future day for causal block-SO test")
    ap.add_argument("--shots", nargs="+", type=int, default=[3, 5, 10, 20, 50])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("/mnt/bigd/bit-e2e/results/mechinterp/phase2/lietrack_clinical_t15"))
    ap.add_argument("--smoke", action="store_true", help="Fast 2-day smoke test (d30, d39) to verify end-to-end pipeline")
    args = ap.parse_args()

    t_start = time.time()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = args.src_dir.resolve()
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = slm.load_chronological_dataset(args.dataset, args.data_dir.resolve(), None)
    dim = int(ds["train"][0]["spikes"].shape[1])
    train_by_day, val_by_day = {}, {}
    for r in ds["train"]:
        train_by_day.setdefault(int(r["day_idx"]), []).append(r)
    for r in ds["val"]:
        val_by_day.setdefault(int(r["day_idx"]), []).append(r)

    num_days = len(train_by_day)
    future_days_all = list(range(args.past_days, num_days))
    future_days = [future_days_all[0], args.near_split_day] if args.smoke else future_days_all
    near_days = [d for d in future_days if d < args.near_split_day]
    far_days = [d for d in future_days if d >= args.near_split_day]
    anchor_day = args.past_days - 1

    tok = subword_ctc.build_tokenizer("char")
    os.chdir(BIT)
    from utils.datasets import DATASET_TO_IDX
    dataset_idx = int(DATASET_TO_IDX[args.dataset])

    m0_ndt, m0_head = lgd.build_ctc_model(args.init.resolve(), tok, device, seed=args.seed, dataset_name=args.dataset)
    ck = torch.load(src / "m0_ckpt.pt", map_location=device, weights_only=False)
    m0_ndt.encoder.load_state_dict(ck["encoder"])
    m0_head.load_state_dict(ck["head"])
    ldt._freeze_model(m0_ndt, m0_head)

    zo = np.load(src / "future_full_oracle.npz")
    oracle_params = {d: (zo["skews"][i], zo["shifts"][i], zo["scales"][i]) for i, d in enumerate(future_days_all)}

    z = np.load(src / f"manifold_r{args.rank}.npz", allow_pickle=True)
    exp = {k: z[k] for k in ("B_rot", "B_sh", "B_sc", "coords", "skews", "shifts", "scales")}
    B_r, B_s, B_c, c_std = ltb.normalize_exported_generators(exp)
    B_rand = slm.make_random_generators_like({"B_rot": B_r, "B_sh": B_s, "B_sc": B_c}, seed=800 + args.rank)
    sk0, sh0, sc0 = exp["skews"][anchor_day], exp["shifts"][anchor_day], exp["scales"][anchor_day]

    say(f"Loading open-vocab causal LM: {args.lm_model} on {device}...")
    lm_scorer = ctc_lm_decoder.CausalLMScorer(args.lm_model, device=device, batch_size=128)
    say(f"Loaded {args.lm_model} cleanly.")

    # ========================================================================
    # STEP 0: STRICT ZERO-LEAKAGE LM HYPERPARAMETER TUNING ON PAST DAYS d0..29
    # ========================================================================
    past_val_days = list(range(0, args.past_days))
    past_adapters = {d: static_param_adapter(exp["skews"][d], exp["shifts"][d], exp["scales"][d]) for d in past_val_days}
    past_lps, past_refs = [], []
    for d in past_val_days:
        rows_d = val_by_day.get(d, [])
        if not rows_d:
            continue
        lps_d, refs_d = collect_ctc_log_probs(m0_ndt, m0_head, rows_d, past_adapters[d], tok, dataset_idx, device)
        past_lps.extend(lps_d)
        past_refs.extend(refs_d)

    rng_tune = random.Random(args.seed)
    tune_idx = rng_tune.sample(range(len(past_lps)), min(40 if args.smoke else 180, len(past_lps)))
    tune_lps = [past_lps[i] for i in tune_idx]
    tune_refs = [past_refs[i] for i in tune_idx]

    grid = [(0.7, 0.5), (1.0, 1.0)] if args.smoke else [
        (a, b) for a in (0.5, 0.8, 1.1) for b in (0.0, 0.5, 1.0, 1.5)
    ]
    tune_table = []
    best_wer = 999.0
    best_alpha, best_beta = 0.8, 0.5
    for a, b in grid:
        res_t = ctc_lm_decoder.decode_log_probs_in_chunks(
            tune_lps, tok, lm_scorer, chunk_size=32, beam_width=args.beam_width, alpha=a, beta=b
        )
        sc = subword_ctc.score_ctc_predictions(tune_refs, [r.text for r in res_t])
        tune_table.append({"alpha": a, "beta": b, "wer": round(sc["wer"], 4), "cer": round(sc["cer"], 4)})
        if sc["wer"] < best_wer:
            best_wer = sc["wer"]
            best_alpha, best_beta = a, b
    say(f"[LM Tune on PAST d0..29 val ONLY] best alpha={best_alpha}, beta={best_beta} -> Past-Val Clinical WER={best_wer*100:.2f}%")

    # Base M0 (d0..9) and full Past Manifold (d0..29) clinical WER
    m0_id_ads = {d: static_param_adapter(np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim)) for d in range(10)}
    m0_d09_eval = eval_adapters_dual(
        m0_ndt, m0_head, val_by_day, m0_id_ads, list(range(10)), tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    past_d029_eval = eval_adapters_dual(
        m0_ndt, m0_head, val_by_day, past_adapters, past_val_days, tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    say(
        f"[Operating Point Check] M0 d0..9: Greedy CER={m0_d09_eval['all']['greedy_cer']*100:.2f}% / WER={m0_d09_eval['all']['greedy_wer']*100:.2f}% "
        f"-> Clinical LM-Beam WER={m0_d09_eval['all']['lm_wer']*100:.2f}% (CER={m0_d09_eval['all']['lm_cer']*100:.2f}%) | "
        f"Past d0..29 Manifold: Greedy CER={past_d029_eval['all']['greedy_cer']*100:.2f}% -> Clinical LM-Beam WER={past_d029_eval['all']['lm_wer']*100:.2f}%"
    )

    # ========================================================================
    # PILLAR 1: ANATOMICAL PLASTICITY & CAUSAL CORTICAL-LOCALITY DISSECTION
    # ========================================================================
    say("=== PILLAR 1: T15 4-Area Anatomical Dissection (v6v / a4 / 55b / d6v x TX/SBP) ===")
    gen_anatomy = [analyze_t15_anatomy_skew(B_r[j]) for j in range(args.rank)]
    # Weighted aggregate of past manifold generators (energy-weighted sum of E^2 across generators)
    agg_past_sq = sum(B_r[j] ** 2 for j in range(args.rank))
    # Construct signed skew matrix whose entrywise squared magnitude equals agg_past_sq
    agg_past_skew = np.triu(np.sqrt(np.maximum(0.0, agg_past_sq)), 1)
    agg_past_skew = agg_past_skew - agg_past_skew.T
    past_generators_agg = analyze_t15_anatomy_skew(agg_past_skew)

    # Chronological era anatomy: Past d0..29 vs Near d30..38 vs Far post-5.5mo-hiatus d39..44
    def _era_agg_anatomy(skews_list: list[np.ndarray]) -> dict:
        sq = sum((0.5 * (s - s.T)) ** 2 for s in skews_list) / max(1, len(skews_list))
        sk_eq = np.triu(np.sqrt(np.maximum(0.0, sq)), 1)
        return analyze_t15_anatomy_skew(sk_eq - sk_eq.T)

    era_anatomy = {
        "past_d0_29_generators_agg": past_generators_agg,
        "past_d10_29_states": _era_agg_anatomy([exp["skews"][d] for d in range(10, args.past_days)]),
        "near_d30_38_oracle": _era_agg_anatomy([oracle_params[d][0] for d in future_days_all if d < args.near_split_day]),
        "far_d39_44_oracle": _era_agg_anatomy([oracle_params[d][0] for d in future_days_all if d >= args.near_split_day]),
        "hiatus_jump_d38_to_d39": analyze_t15_anatomy_skew(oracle_params[args.near_split_day][0] - oracle_params[args.near_split_day - 1][0]),
    }
    daily_anatomy_series = []
    for d in range(args.past_days):
        a = analyze_t15_anatomy_skew(exp["skews"][d])
        daily_anatomy_series.append({
            "day": d, "era": "past", "fro": a["fro_norm"],
            "intra_frac": a["intra_array_frac"], "intra_enrich": a["intra_array_enrichment"],
            "same_wire_enrich": a["compartments"]["same_electrode_tx_sbp"]["enrichment"],
            "tx_tx_frac": a["tx_tx_frac"], "sbp_sbp_frac": a["sbp_sbp_frac"], "tx_sbp_frac": a["tx_sbp_frac"],
        })
    for d in future_days_all:
        a = analyze_t15_anatomy_skew(oracle_params[d][0])
        daily_anatomy_series.append({
            "day": d, "era": "near" if d < args.near_split_day else "far", "fro": a["fro_norm"],
            "intra_frac": a["intra_array_frac"], "intra_enrich": a["intra_array_enrichment"],
            "same_wire_enrich": a["compartments"]["same_electrode_tx_sbp"]["enrichment"],
            "tx_tx_frac": a["tx_tx_frac"], "sbp_sbp_frac": a["sbp_sbp_frac"], "tx_sbp_frac": a["tx_sbp_frac"],
        })

    c_past = past_generators_agg["compartments"]
    c_far = era_anatomy["far_d39_44_oracle"]["compartments"]
    say(
        f"[Observational Anatomy] Past Manifold r={args.rank}: intra-array={past_generators_agg['intra_array_frac']*100:.1f}% "
        f"({past_generators_agg['intra_array_enrichment']:.2f}x) | Same-Wire TX<->SBP={c_past['same_electrode_tx_sbp']['enrichment']:.2f}x | "
        f"Intra-TX-TX={c_past['intra_array_tx_tx']['enrichment']:.2f}x | Inter-TX-TX={c_past['inter_array_tx_tx']['enrichment']:.2f}x"
    )
    say(
        f"[Observational Anatomy] Far Post-Hiatus d39..44 Oracle: intra-array={era_anatomy['far_d39_44_oracle']['intra_array_frac']*100:.1f}% "
        f"({era_anatomy['far_d39_44_oracle']['intra_array_enrichment']:.2f}x) | Same-Wire TX<->SBP={c_far['same_electrode_tx_sbp']['enrichment']:.2f}x"
    )

    # Causal Block-Diagonal SO(D) Intervention on unseen future days
    say(f"--- Causal Block-Diagonal SO(512) Intervention ({args.causal_steps} steps/day on {len(future_days)} future days) ---")
    causal_masks = build_t15_causal_masks(seed=args.seed)
    causal_results = {}
    for cname, cmask in causal_masks.items():
        ads_c = {}
        n_rot_params = int(cmask.sum()) // 2
        for d in future_days:
            ad_c = ltb.optimize_lietrack(
                m0_ndt, m0_head, train_by_day[d],
                MaskedSOAdapter(cmask, l2_reg=1e-3),
                tok, dataset_idx, device,
                steps=25 if args.smoke else args.causal_steps,
                lr_res=3e-3, batch_size=32,
            )
            ads_c[d] = ad_c
        ev = eval_adapters_dual(
            m0_ndt, m0_head, val_by_day, ads_c, future_days, tok, dataset_idx, device,
            lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
        )
        ev["n_rot_params"] = n_rot_params
        causal_results[cname] = ev
        say(
            f"[Causal {cname:20s} | {n_rot_params:6d} rot_p] "
            f"All: CER={ev['all']['greedy_cer']*100:.2f}% -> LM-WER={ev['all']['lm_wer']*100:.2f}% | "
            f"Near LM-WER={ev['near']['lm_wer']*100:.2f}% | Far LM-WER={ev['far']['lm_wer']*100:.2f}%"
        )

    # ========================================================================
    # PILLAR 2: CLINICAL LM-BEAM WER EVALUATION OF LIETRACK (HOLD / ORACLE / CEILING / ROLLING)
    # ========================================================================
    say("=== PILLAR 2: Clinical-WER LM-Beam Evaluation of LieTrack on Unseen Future d30..44 ===")
    hold_ads = {d: static_param_adapter(sk0, sh0, sc0) for d in future_days}
    oracle_ads = {d: static_param_adapter(*oracle_params[d]) for d in future_days}

    hold_eval = eval_adapters_dual(
        m0_ndt, m0_head, val_by_day, hold_ads, future_days, tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    oracle_eval = eval_adapters_dual(
        m0_ndt, m0_head, val_by_day, oracle_ads, future_days, tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    say(
        f"[Hold d{anchor_day}] All CER={hold_eval['all']['greedy_cer']*100:.2f}% -> Clinical LM-WER={hold_eval['all']['lm_wer']*100:.2f}% "
        f"(Near={hold_eval['near']['lm_wer']*100:.2f}%, Far={hold_eval['far']['lm_wer']*100:.2f}%)"
    )
    say(
        f"[Full SO(512) Oracle] All CER={oracle_eval['all']['greedy_cer']*100:.2f}% -> Clinical LM-WER={oracle_eval['all']['lm_wer']*100:.2f}% "
        f"(Near={oracle_eval['near']['lm_wer']*100:.2f}%, Far={oracle_eval['far']['lm_wer']*100:.2f}%)"
    )

    # Fixed Lie (r=8) Ceiling
    ceil_ads = {}
    for d in future_days:
        ceil_ads[d] = ltb.optimize_lietrack(
            m0_ndt, m0_head, train_by_day[d],
            ltb.LieTrackAdapter(sk0, sh0, sc0, B_r, B_s, B_c, l2_coord=1e-3, use_residual=False),
            tok, dataset_idx, device, steps=20 if args.smoke else 80, lr_coord=0.10, batch_size=32,
        )
    ceiling_eval = eval_adapters_dual(
        m0_ndt, m0_head, val_by_day, ceil_ads, future_days, tok, dataset_idx, device,
        lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
    )
    say(
        f"[Fixed Lie r={args.rank} Ceiling] All CER={ceiling_eval['all']['greedy_cer']*100:.2f}% -> "
        f"Clinical LM-WER={ceiling_eval['all']['lm_wer']*100:.2f}% (Near={ceiling_eval['near']['lm_wer']*100:.2f}%, Far={ceiling_eval['far']['lm_wer']*100:.2f}%)"
    )

    shots_list = [5] if args.smoke else list(args.shots)
    rolling_clinical = {}
    for n_shots in shots_list:
        supports = {}
        for d in future_days:
            rng_d = random.Random(args.seed + 3000 * d + n_shots)
            supports[d] = rng_d.sample(train_by_day[d], min(n_shots, len(train_by_day[d])))

        steps_n = 10 if args.smoke else (25 if n_shots <= 10 else 40)
        l2_res_n = 25.0 if n_shots <= 5 else (5.0 if n_shots <= 20 else 1.0)
        lr_res_n = 1.5e-3 if n_shots <= 5 else 2.5e-3

        ads_lie, ads_lt, ads_full, ads_aff, ads_rnd = {}, {}, {}, {}, {}
        st_lie = (sk0, sh0, sc0)
        st_lt = (sk0, sh0, sc0)
        st_full = (sk0, sh0, sc0)
        st_rnd = (sk0, sh0, sc0)
        Br_lt, Bs_lt, Bc_lt = B_r.copy(), B_s.copy(), B_c.copy()

        for d in future_days:
            ad_a = ltb.optimize_lietrack(
                m0_ndt, m0_head, supports[d],
                ltb.LieTrackAdapter(*st_lie, B_r, B_s, B_c, l2_coord=5e-2, use_residual=False),
                tok, dataset_idx, device, steps=steps_n, lr_coord=0.08,
            )
            ads_lie[d] = ad_a
            st_lie = ad_a.export_numpy()

            ad_b = ltb.optimize_lietrack(
                m0_ndt, m0_head, supports[d],
                ltb.LieTrackAdapter(*st_lt, Br_lt, Bs_lt, Bc_lt, l2_coord=5e-2, l2_res=l2_res_n, use_residual=True),
                tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=lr_res_n,
            )
            ads_lt[d] = ad_b
            st_lt = ad_b.export_numpy()
            res_np = ad_b.export_residual_numpy()
            if res_np is not None:
                Br_lt, Bs_lt, Bc_lt = ltb.fold_residual_into_basis(Br_lt, Bs_lt, Bc_lt, *res_np, max_rank=args.rank + 8)

            ad_c = ltb.optimize_lietrack(
                m0_ndt, m0_head, supports[d],
                ldt._make_full_ortho_init(*st_full, l2_trust=5e-2),
                tok, dataset_idx, device, steps=steps_n, lr_res=2e-3,
            )
            ads_full[d] = ad_c
            raw_c = ad_c.skew_raw[0].detach().float().cpu().numpy()
            st_full = (
                (raw_c - raw_c.T).astype(np.float64),
                ad_c.shift[0].detach().float().cpu().numpy().astype(np.float64),
                ad_c.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
            )

            ad_d = ltb.optimize_lietrack(
                m0_ndt, m0_head, supports[d],
                ltb.AffineStartAdapter(*st_full, l2_reg=5e-2),
                tok, dataset_idx, device, steps=steps_n, lr_res=1.5e-3,
            )
            ads_aff[d] = ad_d

            ad_e = ltb.optimize_lietrack(
                m0_ndt, m0_head, supports[d],
                ltb.LieTrackAdapter(*st_rnd, *B_rand, l2_coord=5e-2, use_residual=False),
                tok, dataset_idx, device, steps=steps_n, lr_coord=0.08,
            )
            ads_rnd[d] = ad_e
            st_rnd = ad_e.export_numpy()

        row = {}
        for name, ad_map in [
            ("lie_fixed_basis", ads_lie),
            ("lietrack_hybrid", ads_lt),
            ("full_so", ads_full),
            ("b2t_affine", ads_aff),
            ("random_lie", ads_rnd),
        ]:
            row[name] = eval_adapters_dual(
                m0_ndt, m0_head, val_by_day, ad_map, future_days, tok, dataset_idx, device,
                lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
            )
        rolling_clinical[f"N={n_shots}"] = row
        say(
            f"[Clinical WER N={n_shots:2d}] LieTrack={row['lietrack_hybrid']['all']['lm_wer']*100:.2f}% "
            f"(Near {row['lietrack_hybrid']['near']['lm_wer']*100:.1f}%, Far {row['lietrack_hybrid']['far']['lm_wer']*100:.1f}%) | "
            f"FixedLie={row['lie_fixed_basis']['all']['lm_wer']*100:.2f}% | "
            f"FullSO={row['full_so']['all']['lm_wer']*100:.2f}% | "
            f"Affine={row['b2t_affine']['all']['lm_wer']*100:.2f}% | "
            f"Rand={row['random_lie']['all']['lm_wer']*100:.2f}%"
        )

    # ========================================================================
    # PILLAR 3: ZERO-LABEL (N=0) LLM-GUIDED LIETRACK CONTINUAL SELF-RECALIBRATION
    # ========================================================================
    say("=== PILLAR 3: ZERO-LABEL (N=0) LLM-Guided Continual Self-Recalibration across Unseen d30..44 ===")
    unlabeled_pools = {}
    for d in future_days:
        rng_u = random.Random(args.seed + 9000 + d)
        pool_src = train_by_day[d]
        k_pool = min(32 if args.smoke else args.zero_label_pool, len(pool_src))
        picked = rng_u.sample(pool_src, k_pool)
        # Strip ground-truth sentences completely!
        unlabeled_pools[d] = [{k_r: v_r for k_r, v_r in r.items() if k_r != "sentence"} for r in picked]

    zero_label_methods = [
        ("lm_lietrack", True),
        ("lm_fixed_lie", True),
        ("greedy_lietrack", False),
        ("lm_full_so", True),
        ("lm_b2t_affine", True),
        ("lm_random_lie", True),
    ]
    zero_label_results = {}
    em_steps = 8 if args.smoke else 20
    em_beam = 16 if not args.smoke else 12

    for mname, use_lm_em in zero_label_methods:
        ads_u = {}
        st_u = (sk0, sh0, sc0)
        Br_u, Bs_u, Bc_u = B_r.copy(), B_s.copy(), B_c.copy()
        pseudo_stats = []

        for d in future_days:
            cur_ad: nn.Module = static_param_adapter(*st_u)
            for rnd_idx, keep_frac in enumerate((0.60, 0.75)):
                beam_u = decode_unlabeled_for_pseudo(
                    m0_ndt, m0_head, unlabeled_pools[d], cur_ad, tok, dataset_idx, device,
                    lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=em_beam, use_lm=use_lm_em,
                )
                pseudo_rows = select_confident_pseudo_rows(
                    unlabeled_pools[d], beam_u, keep_frac=keep_frac, use_lm_score=use_lm_em
                )
                if not pseudo_rows:
                    continue
                if mname in ("lm_lietrack", "greedy_lietrack"):
                    ad_step = ltb.optimize_lietrack(
                        m0_ndt, m0_head, pseudo_rows,
                        ltb.LieTrackAdapter(*st_u, Br_u, Bs_u, Bc_u, l2_coord=1e-1, l2_res=40.0, use_residual=True),
                        tok, dataset_idx, device, steps=em_steps, lr_coord=0.06, lr_res=1.0e-3,
                    )
                    st_step = ad_step.export_numpy()
                elif mname == "lm_fixed_lie":
                    ad_step = ltb.optimize_lietrack(
                        m0_ndt, m0_head, pseudo_rows,
                        ltb.LieTrackAdapter(*st_u, B_r, B_s, B_c, l2_coord=1e-1, use_residual=False),
                        tok, dataset_idx, device, steps=em_steps, lr_coord=0.06,
                    )
                    st_step = ad_step.export_numpy()
                elif mname == "lm_full_so":
                    ad_step = ltb.optimize_lietrack(
                        m0_ndt, m0_head, pseudo_rows,
                        ldt._make_full_ortho_init(*st_u, l2_trust=2e-1),
                        tok, dataset_idx, device, steps=em_steps, lr_res=1.2e-3,
                    )
                    raw_s = ad_step.skew_raw[0].detach().float().cpu().numpy()
                    st_step = (
                        (raw_s - raw_s.T).astype(np.float64),
                        ad_step.shift[0].detach().float().cpu().numpy().astype(np.float64),
                        ad_step.log_scale[0].detach().float().cpu().numpy().astype(np.float64),
                    )
                elif mname == "lm_b2t_affine":
                    ad_step = ltb.optimize_lietrack(
                        m0_ndt, m0_head, pseudo_rows,
                        ltb.AffineStartAdapter(*st_u, l2_reg=2e-1),
                        tok, dataset_idx, device, steps=em_steps, lr_res=1.0e-3,
                    )
                    # Affine has no SO(D) projection back into skew; keep evaluating ad_step directly for round 2
                    st_step = st_u
                elif mname == "lm_random_lie":
                    ad_step = ltb.optimize_lietrack(
                        m0_ndt, m0_head, pseudo_rows,
                        ltb.LieTrackAdapter(*st_u, *B_rand, l2_coord=1e-1, use_residual=False),
                        tok, dataset_idx, device, steps=em_steps, lr_coord=0.06,
                    )
                    st_step = ad_step.export_numpy()
                else:
                    raise ValueError(mname)

                cur_ad = ad_step
                if rnd_idx == 1:
                    st_u = st_step
                    if mname in ("lm_lietrack", "greedy_lietrack"):
                        res_np = ad_step.export_residual_numpy()
                        if res_np is not None and float(np.linalg.norm(res_np[0], "fro")) >= 0.35:
                            Br_u, Bs_u, Bc_u = ltb.fold_residual_into_basis(
                                Br_u, Bs_u, Bc_u, *res_np, max_rank=args.rank + 8
                            )
                    pseudo_stats.append({"day": d, "n_kept": len(pseudo_rows)})
            ads_u[d] = cur_ad

        ev_u = eval_adapters_dual(
            m0_ndt, m0_head, val_by_day, ads_u, future_days, tok, dataset_idx, device,
            lm_scorer, alpha=best_alpha, beta=best_beta, beam_width=args.beam_width, near_split_day=args.near_split_day,
        )
        ev_u["mean_pseudo_kept"] = round(float(np.mean([p["n_kept"] for p in pseudo_stats])) if pseudo_stats else 0.0, 1)
        zero_label_results[mname] = ev_u
        say(
            f"[Zero-Label N=0 {mname:16s}] All: CER={ev_u['all']['greedy_cer']*100:.2f}% -> Clinical LM-WER={ev_u['all']['lm_wer']*100:.2f}% "
            f"(Near={ev_u['near']['lm_wer']*100:.2f}%, Far={ev_u['far']['lm_wer']*100:.2f}%) | kept={ev_u['mean_pseudo_kept']}"
        )

    elapsed_min = round((time.time() - t_start) / 60.0, 2)
    summary = {
        "dataset": args.dataset,
        "lm_model": args.lm_model,
        "rank": args.rank,
        "beam_width": args.beam_width,
        "lm_tune_past_only": {"best_alpha": best_alpha, "best_beta": best_beta, "best_past_wer": round(best_wer, 4), "grid": tune_table},
        "operating_points": {"m0_d0_9": m0_d09_eval, "past_d0_29_manifold": past_d029_eval},
        "future_days": future_days,
        "near_days": near_days,
        "far_days": far_days,
        "pillar1_anatomy": {
            "generators": gen_anatomy,
            "eras": era_anatomy,
            "daily_series": daily_anatomy_series,
            "causal_interventions": causal_results,
        },
        "pillar2_clinical_supervised": {
            "hold": hold_eval,
            "oracle": oracle_eval,
            "fixed_lie_ceiling": ceiling_eval,
            "rolling": rolling_clinical,
        },
        "pillar3_zero_label": zero_label_results,
        "elapsed_min": elapsed_min,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write clean, reviewer-ready markdown report
    lines = [
        f"# LieTrack Clinical-WER, Zero-Label LLM-Guided Traversal & T15 4-Area Anatomical Plasticity Dissection",
        "",
        f"- **Dataset:** `{args.dataset}` (512-ch, 45 sessions / 20 months, `BIT-test` locked) | **Open-Vocab LM:** `{args.lm_model}` (`beam_width={args.beam_width}`)",
        f"- **Zero-Leakage LM Tune (Past `d0..29` val only):** `alpha={best_alpha}`, `beta={best_beta}` (Past-Val WER `{best_wer*100:.2f}%`)",
        f"- **Clinical Operating Point (`M0` on `d0..9` val):** Greedy `{m0_d09_eval['all']['greedy_cer']*100:.2f}%` CER / `{m0_d09_eval['all']['greedy_wer']*100:.2f}%` WER → **Clinical LM-Beam `{m0_d09_eval['all']['lm_wer']*100:.2f}%` WER** (`{m0_d09_eval['all']['lm_cer']*100:.2f}%` CER)",
        f"- **Past Manifold (`r={args.rank}`, `d0..29` val):** Greedy `{past_d029_eval['all']['greedy_cer']*100:.2f}%` CER → **Clinical LM-Beam `{past_d029_eval['all']['lm_wer']*100:.2f}%` WER**",
        f"- **Runtime:** `{elapsed_min:.2f} min`",
        "",
        "## Pillar 1 — T15 4-Area Anatomical Plasticity Dissection (`v6v / a4 / 55b / d6v × TX/SBP`)",
        "",
        "### Biophysical Compartment Enrichment (1.00× = isotropic random uniform across 130,816 pairs)",
        "",
        "| Compartment | Pair Share | Past Manifold `r=8` Energy (Enrich) | Near `d30..38` Oracle (Enrich) | Far Post-Hiatus `d39..44` Oracle (Enrich) |",
        "|---|---:|---:|---:|---:|",
    ]
    for ck_name in (
        "same_electrode_tx_sbp",
        "intra_array_tx_tx",
        "intra_array_sbp_sbp",
        "intra_array_tx_sbp_diff_wire",
        "inter_array_tx_tx",
        "inter_array_sbp_sbp",
        "inter_array_tx_sbp",
    ):
        cp = past_generators_agg["compartments"][ck_name]
        cn = era_anatomy["near_d30_38_oracle"]["compartments"][ck_name]
        cf = era_anatomy["far_d39_44_oracle"]["compartments"][ck_name]
        lines.append(
            f"| `{ck_name}` | {cp['pair_frac']*100:.2f}% | "
            f"{cp['energy_frac']*100:.2f}% (**{cp['enrichment']:.2f}×**) | "
            f"{cn['energy_frac']*100:.2f}% (**{cn['enrichment']:.2f}×**) | "
            f"{cf['energy_frac']*100:.2f}% (**{cf['enrichment']:.2f}×**) |"
        )

    lines += [
        "",
        "### Causal Geometric Constraint Intervention on Unseen Future Days (`d30..44`)",
        "",
        "| Constraint | Rot Params | All Greedy CER | **All Clinical LM-WER** | Near `d30..38` LM-WER | Far `d39..44` LM-WER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cname in ("full_so512", "anatomical_4x_so128", "shuffled_4x_so128", "modality_2x_so256", "shuffled_2x_so256", "shift_scale_only"):
        r = causal_results[cname]
        lines.append(
            f"| `{cname}` | {r['n_rot_params']:,} | {r['all']['greedy_cer']*100:.2f}% | "
            f"**{r['all']['lm_wer']*100:.2f}%** | {r['near']['lm_wer']*100:.2f}% | {r['far']['lm_wer']*100:.2f}% |"
        )

    lines += [
        "",
        "## Pillar 2 — Clinical LM-Beam WER of `LieTrack` across Unseen Future `d30..44`",
        "",
        f"- **Hold `d{anchor_day}`:** Greedy CER `{hold_eval['all']['greedy_cer']*100:.2f}%` → **Clinical LM-WER `{hold_eval['all']['lm_wer']*100:.2f}%`** (Near `{hold_eval['near']['lm_wer']*100:.2f}%`, Far `{hold_eval['far']['lm_wer']*100:.2f}%`)",
        f"- **Fixed Lie `r={args.rank}` Ceiling:** Greedy CER `{ceiling_eval['all']['greedy_cer']*100:.2f}%` → **Clinical LM-WER `{ceiling_eval['all']['lm_wer']*100:.2f}%`** (Near `{ceiling_eval['near']['lm_wer']*100:.2f}%`, Far `{ceiling_eval['far']['lm_wer']*100:.2f}%`)",
        f"- **Full `SO(512)` Oracle:** Greedy CER `{oracle_eval['all']['greedy_cer']*100:.2f}%` → **Clinical LM-WER `{oracle_eval['all']['lm_wer']*100:.2f}%`** (Near `{oracle_eval['near']['lm_wer']*100:.2f}%`, Far `{oracle_eval['far']['lm_wer']*100:.2f}%`)",
        "",
        "| Shots $N$/day | Fixed Lie (LM-WER) | **LieTrack Ours (LM-WER, Near/Far)** | Full `SO(512)` (LM-WER) | B2T Affine (LM-WER) | Random Null (LM-WER) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n_shots in shots_list:
        r = rolling_clinical[f"N={n_shots}"]
        lines.append(
            f"| {n_shots} | {r['lie_fixed_basis']['all']['lm_wer']*100:.2f}% | "
            f"**{r['lietrack_hybrid']['all']['lm_wer']*100:.2f}%** ({r['lietrack_hybrid']['near']['lm_wer']*100:.1f}/{r['lietrack_hybrid']['far']['lm_wer']*100:.1f}) | "
            f"{r['full_so']['all']['lm_wer']*100:.2f}% | {r['b2t_affine']['all']['lm_wer']*100:.2f}% | {r['random_lie']['all']['lm_wer']*100:.2f}% |"
        )

    lines += [
        "",
        "## Pillar 3 — Zero-Label (`N = 0`) LLM-Guided Continual Self-Recalibration (`d30..44`)",
        "",
        "| Zero-Label Method (`N=0`) | All Greedy CER | **All Clinical LM-WER** | Near `d30..38` LM-WER | Far `d39..44` LM-WER | Δ vs Hold LM-WER |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `hold_d{anchor_day}` (no adapt) | {hold_eval['all']['greedy_cer']*100:.2f}% | **{hold_eval['all']['lm_wer']*100:.2f}%** | {hold_eval['near']['lm_wer']*100:.2f}% | {hold_eval['far']['lm_wer']*100:.2f}% | `0.00 pp` |",
    ]
    for mname, _ in zero_label_methods:
        r = zero_label_results[mname]
        delta = (r["all"]["lm_wer"] - hold_eval["all"]["lm_wer"]) * 100.0
        lines.append(
            f"| `{mname}` | {r['all']['greedy_cer']*100:.2f}% | **{r['all']['lm_wer']*100:.2f}%** | "
            f"{r['near']['lm_wer']*100:.2f}% | {r['far']['lm_wer']*100:.2f}% | `{delta:+.2f} pp` |"
        )

    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"ALL DONE in {elapsed_min:.2f} min! Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

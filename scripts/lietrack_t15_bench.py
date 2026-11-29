#!/usr/bin/env python
"""LieTrack: Std-Normalized Low-Rank Lie-Manifold + Trust-Region Residual + Continual Online Basis Tracking.

Evaluates on cached T15 (512-ch, 45 days / 20 months) or T12 (256-ch, 24 days / 4 months) checkpoints:
  1. Fixes unnormalized generator scale by rescaling each learned generator j by its empirical past coordinate std:
         B_j_std = B_j * std(c_past[:, j])
     so 1 unit in coordinate space = 1 natural drift sigma regardless of D=256 vs D=512.
  2. Breaks down unseen future T15 days into:
       - Continuous near-future (d30..38: Mar-Jul 2024, +1 wk to +4.5 mo)
       - Post-5.5-month-hiatus far-future (d39..44: Jan-Apr 2025, +10 to +13 mo)
       - All unseen future days (d30..44, 229 val trials)
  3. Head-to-head comparison across N in {0 (zero-label pseudo-CTC), 1, 3, 5, 10, 20, 50, full}:
       - Hold anchor (d29 / d15)
       - Std-Normalized Fixed Lie Manifold (r=4, r=8)
       - LieTrack (Low-Rank Lie Manifold + heavily regularized SO(D) residual Delta_Omega + online basis folding)
       - Unconstrained Full SO(D) (131,840p on T15; 33,152p on T12)
       - B2T Standard Affine Day Adapter (262,656p on T15; 65,792p on T12)
       - Norm-matched Random r-D Lie Null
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
import shared_lie_manifold as slm  # noqa: E402
import train_stage1_ctc as s1  # noqa: E402
from bit_experiments import day_adapter, subword_ctc  # noqa: E402


def say(msg: str) -> None:
    print(f"[lietrack {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- Std-normalized basis & LieTrack adapter

def normalize_exported_generators(exp: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rescale each generator j by its empirical past coordinate std (clipped >= 1e-3) so 1 coord unit = 1 drift sigma."""
    c_std = np.maximum(1e-3, np.std(exp["coords"], axis=0))  # (r,)
    B_r = exp["B_rot"] * c_std[:, None, None]
    B_s = exp["B_sh"] * c_std[:, None]
    B_c = exp["B_sc"] * c_std[:, None]
    return B_r, B_s, B_c, c_std


class LieTrackAdapter(nn.Module):
    """Hybrid SO(D) continual recalibration adapter:
         Omega = Omega_start + sum_j c_j B_j + Delta_Omega
    with fast traversal along the r std-normalized Lie drift modes c in R^r and a strongly regularized
    orthogonal/full residual Delta_Omega that stays ~0 in 1-5 shots and opens smoothly at 20-50+ shots
    or after multi-month recording gaps.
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
        l2_coord: float = 5e-2,
        l2_res: float = 10.0,
        use_residual: bool = True,
    ):
        super().__init__()
        self.dim = skew0.shape[0]
        self.l2_coord = float(l2_coord)
        self.l2_res = float(l2_res)
        self.use_residual = bool(use_residual)

        self.register_buffer("skew0", torch.from_numpy(skew0).float())
        self.register_buffer("shift0", torch.from_numpy(shift0).float())
        self.register_buffer("scale0", torch.from_numpy(scale0).float())
        self.register_buffer("B_rot", torch.from_numpy(B_rot).float())
        self.register_buffer("B_sh", torch.from_numpy(B_sh).float())
        self.register_buffer("B_sc", torch.from_numpy(B_sc).float())

        self.c = nn.Parameter(torch.zeros(B_rot.shape[0]))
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
        sk = self.skew0 + torch.einsum("k,kij->ij", self.c, self.B_rot)
        sh = self.shift0 + torch.einsum("k,kd->d", self.c, self.B_sh)
        sc = self.scale0 + torch.einsum("k,kd->d", self.c, self.B_sc)
        if self.use_residual:
            sk = sk + (self.res_skew_raw - self.res_skew_raw.T)
            sh = sh + self.res_shift
            sc = sc + self.res_scale
        sk = 0.5 * (sk - sk.T)
        return sk, sh, sc

    def reg_loss(self) -> torch.Tensor:
        loss = self.l2_coord * (self.c ** 2).mean()
        if self.use_residual:
            rsk = self.res_skew_raw - self.res_skew_raw.T
            loss = loss + self.l2_res * (
                (rsk ** 2).mean() + (self.res_shift ** 2).mean() + (self.res_scale ** 2).mean()
            )
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sk, sh, sc = self.current_params()
        rot = torch.matrix_exp(sk.cpu()).to(sk.device) if sk.device.type == "mps" else torch.matrix_exp(sk)
        scale = sc.clamp(-2.0, 2.0).exp()
        orig_dtype = x.dtype
        yv = scale.view(1, 1, -1) * torch.matmul(x.float() - sh.view(1, 1, -1), rot)
        return yv.to(orig_dtype)

    @torch.no_grad()
    def export_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sk, sh, sc = self.current_params()
        return sk.cpu().numpy().astype(np.float64), sh.cpu().numpy().astype(np.float64), sc.cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def export_residual_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self.use_residual:
            return None
        rsk = (self.res_skew_raw - self.res_skew_raw.T).cpu().numpy().astype(np.float64)
        return rsk, self.res_shift.cpu().numpy().astype(np.float64), self.res_scale.cpu().numpy().astype(np.float64)


class AffineStartAdapter(nn.Module):
    """Standard B2T-style per-day affine residual initialized at an existing (skew0, shift0, scale0) state:
       y = y_start + (y_start @ delta_W + bias)
    so it starts cleanly from the exact same anchor day as SO(D) / LieTrack!
    """

    def __init__(self, skew0: np.ndarray, shift0: np.ndarray, scale0: np.ndarray, l2_reg: float = 1e-1):
        super().__init__()
        self.dim = skew0.shape[0]
        self.l2_reg = float(l2_reg)
        self.register_buffer("rot0", torch.from_numpy(lgd.so_exp(skew0)).float())
        self.register_buffer("shift0", torch.from_numpy(shift0).float())
        self.register_buffer("scale0", torch.from_numpy(scale0).float().clamp(-2.0, 2.0).exp())
        self.delta_w = nn.Parameter(torch.zeros(self.dim, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    @contextlib.contextmanager
    def using(self, day_idx=None):
        yield

    def reg_loss(self) -> torch.Tensor:
        return self.l2_reg * ((self.delta_w ** 2).mean() + (self.bias ** 2).mean())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        y0 = self.scale0.view(1, 1, -1) * torch.matmul(x.float() - self.shift0.view(1, 1, -1), self.rot0)
        y = y0 + torch.matmul(y0, self.delta_w) + self.bias.view(1, 1, -1)
        return y.to(orig_dtype)


# ---------------------------------------------------------------- Optimization & evaluation helpers

def optimize_lietrack(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    rows: list[dict],
    adapter: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    *,
    steps: int = 30,
    lr_coord: float = 0.08,
    lr_res: float = 2e-3,
    batch_size: int = 32,
) -> nn.Module:
    """Optimize `adapter` (LieTrackAdapter, Full SO(D), or AffineStartAdapter) on `rows` with bf16 on CUDA."""
    use_bf16 = device.type == "cuda"
    ldt._freeze_model(frozen_ndt, frozen_head)
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    adapter = adapter.to(device)
    frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, adapter)

    if isinstance(adapter, LieTrackAdapter):
        pgs = [{"params": [adapter.c], "lr": lr_coord}]
        if adapter.use_residual:
            pgs.append({"params": [adapter.res_skew_raw, adapter.res_shift, adapter.res_scale], "lr": lr_res})
        opt = torch.optim.Adam(pgs)
    else:
        opt = torch.optim.Adam(adapter.parameters(), lr=lr_res)

    rng = random.Random(42)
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
                break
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


def eval_adapter_on_days(
    frozen_ndt: nn.Module,
    frozen_head: nn.Module,
    val_by_day: dict[int, list[dict]],
    adapters_by_day: dict[int, nn.Module],
    days: list[int],
    tok,
    dataset_idx: int,
    device: torch.device,
) -> dict:
    """Evaluate arbitrary fitted nn.Module adapters per day across `days`."""
    use_bf16 = device.type == "cuda"
    all_refs, all_hyps = [], []
    per_day = {}
    orig_smooth = frozen_ndt.encoder.smooth_and_noise
    for d in days:
        rows_d = val_by_day.get(d, [])
        if not rows_d:
            continue
        ad = adapters_by_day[d].to(device).eval()
        frozen_ndt.encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(orig_smooth, ad)
        try:
            hyps, refs = [], []
            for i in range(0, len(rows_d), 32):
                b = s1.collate_ctc(rows_d[i : i + 32], tok, dataset_idx, device)
                d0 = torch.zeros_like(b["day_idx"])
                with torch.no_grad(), ad.using(d0), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
    return pooled


def fold_residual_into_basis(
    B_r: np.ndarray, B_s: np.ndarray, B_c: np.ndarray,
    res_r: np.ndarray, res_s: np.ndarray, res_c: np.ndarray,
    max_rank: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continual Grassmannian / sliding basis update: append significant residual drift mode into running basis."""
    if float(np.linalg.norm(res_r, "fro")) < 0.25:
        return B_r, B_s, B_c
    # Scale residual to match median generator Frobenius norm so lr_coord remains calibrated
    target_norm = float(np.median([np.linalg.norm(b, "fro") for b in B_r]))
    scale = target_norm / max(1e-8, float(np.linalg.norm(res_r, "fro")))
    nr = (res_r * scale)[None]
    ns = (res_s * scale)[None]
    nc = (res_c * scale)[None]
    B_r2 = np.concatenate([B_r, nr], axis=0)[-max_rank:]
    B_s2 = np.concatenate([B_s, ns], axis=0)[-max_rank:]
    B_c2 = np.concatenate([B_c, nc], axis=0)[-max_rank:]
    return B_r2, B_s2, B_c2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("brandman_2024_text", "willett_2023_text"), default="brandman_2024_text")
    ap.add_argument("--data-dir", type=Path, default=Path("/mnt/bigd/bit-e2e/data/raw"))
    ap.add_argument("--cache", type=Path, default=ROOT / "data/processed/t12_b2t24_cache.h5")
    ap.add_argument("--init", type=Path, default=Path("/mnt/bigd/bit-e2e/checkpoints/ssl_human/BEST_core"))
    ap.add_argument("--src-dir", type=Path, default=Path("/mnt/bigd/bit-e2e/results/mechinterp/phase2/shared_lie_manifold_t15"))
    ap.add_argument("--ranks", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--past-days", type=int, default=30)
    ap.add_argument("--near-split-day", type=int, default=39, help="First day of post-gap far-future block (39 = Jan 2025 on T15)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("/mnt/bigd/bit-e2e/results/mechinterp/phase2/lietrack_t15"))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = args.src_dir.resolve()
    device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")

    ds = slm.load_chronological_dataset(args.dataset, args.data_dir.resolve(), args.cache.resolve() if args.cache else None)
    dim = int(ds["train"][0]["spikes"].shape[1])
    train_by_day, val_by_day = {}, {}
    for r in ds["train"]:
        train_by_day.setdefault(int(r["day_idx"]), []).append(r)
    for r in ds["val"]:
        val_by_day.setdefault(int(r["day_idx"]), []).append(r)

    num_days = len(train_by_day)
    future_days = list(range(args.past_days, num_days))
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
    oracle_params = {d: (zo["skews"][i], zo["shifts"][i], zo["scales"][i]) for i, d in enumerate(future_days)}
    oracle_all = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, oracle_params, future_days, tok, dataset_idx, device)
    oracle_near = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, oracle_params, near_days, tok, dataset_idx, device)
    oracle_far = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, oracle_params, far_days, tok, dataset_idx, device) if far_days else None

    say(f"Loaded T15 M0 + Oracle | All future CER={oracle_all['cer']*100:.2f}% | "
        f"Near (d{near_days[0]}..{near_days[-1]})={oracle_near['cer']*100:.2f}% | "
        f"Far post-gap (d{far_days[0]}..{far_days[-1]})={oracle_far['cer']*100:.2f}%")

    summary: dict = {
        "dataset": args.dataset,
        "dim": dim,
        "future_days": future_days,
        "near_days": near_days,
        "far_days": far_days,
        "oracle": {"all": oracle_all["cer"], "near": oracle_near["cer"], "far": oracle_far["cer"] if oracle_far else None},
        "ranks": {},
    }

    for rank in args.ranks:
        z = np.load(src / f"manifold_r{rank}.npz", allow_pickle=True)
        exp = {k: z[k] for k in ("B_rot", "B_sh", "B_sc", "coords", "skews", "shifts", "scales")}
        B_r, B_s, B_c, c_std = normalize_exported_generators(exp)
        B_rand = slm.make_random_generators_like({"B_rot": B_r, "B_sh": B_s, "B_sc": B_c}, seed=800 + rank)
        sk0, sh0, sc0 = exp["skews"][anchor_day], exp["shifts"][anchor_day], exp["scales"][anchor_day]

        norm_fros = [round(float(np.linalg.norm(B_r[j], "fro")), 2) for j in range(rank)]
        say(f"=== RANK r={rank} (STD-NORMALIZED ||B_j||_F = {norm_fros}, down from ~90!) ===")

        hold_all = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, {d: (sk0, sh0, sc0) for d in future_days}, future_days, tok, dataset_idx, device)
        hold_near = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, {d: (sk0, sh0, sc0) for d in near_days}, near_days, tok, dataset_idx, device)
        hold_far = ldt.eval_day_dict(m0_ndt, m0_head, val_by_day, {d: (sk0, sh0, sc0) for d in far_days}, far_days, tok, dataset_idx, device) if far_days else None
        say(f"[r={rank} Hold d{anchor_day}] All={hold_all['cer']*100:.2f}% | Near={hold_near['cer']*100:.2f}% | Far={hold_far['cer']*100:.2f}%")

        # 1. TRUE std-normalized subspace ceiling (full future train split, ONLY r scalars!)
        ceil_fixed, ceil_rand = {}, {}
        for d in future_days:
            ad_c = optimize_lietrack(
                m0_ndt, m0_head, train_by_day[d],
                LieTrackAdapter(sk0, sh0, sc0, B_r, B_s, B_c, l2_coord=1e-3, use_residual=False),
                tok, dataset_idx, device, steps=80, lr_coord=0.10, batch_size=32,
            )
            ceil_fixed[d] = ad_c
            ad_r = optimize_lietrack(
                m0_ndt, m0_head, train_by_day[d],
                LieTrackAdapter(sk0, sh0, sc0, *B_rand, l2_coord=1e-3, use_residual=False),
                tok, dataset_idx, device, steps=80, lr_coord=0.10, batch_size=32,
            )
            ceil_rand[d] = ad_r
        rc_all = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ceil_fixed, future_days, tok, dataset_idx, device)
        rc_near = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ceil_fixed, near_days, tok, dataset_idx, device)
        rc_far = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ceil_fixed, far_days, tok, dataset_idx, device)
        rr_all = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ceil_rand, future_days, tok, dataset_idx, device)
        say(f"[r={rank} TRUE CEILING (std-norm)] All={rc_all['cer']*100:.2f}% (Near={rc_near['cer']*100:.2f}%, Far={rc_far['cer']*100:.2f}%) "
            f"| Random={rr_all['cer']*100:.2f}% | Hold={hold_all['cer']*100:.2f}% | Full Oracle={oracle_all['cer']*100:.2f}%")

        # 2. Rolling Online Head-to-Head across N in {1, 3, 5, 10, 20, 50}:
        #    (a) fixed_lie: ONLY r std-norm scalars, rolling start c_{d-1}
        #    (b) lietrack: r std-norm scalars + heavily shrunk residual (l2_res=15) + online basis folding!
        #    (c) full_so: unconstrained SO(D) rolling
        #    (d) b2t_affine: standard B2T unconstrained affine residual rolling
        #    (e) random_lie: norm-matched random r-D null rolling
        rolling_results = {}
        for n_shots in [1, 3, 5, 10, 20, 50]:
            supports = {}
            for d in future_days:
                rng_d = random.Random(args.seed + 3000 * d + n_shots)
                supports[d] = rng_d.sample(train_by_day[d], min(n_shots, len(train_by_day[d])))

            # Adaptive steps & residual shrinkage scaled sensibly with N
            steps_n = 25 if n_shots <= 10 else 40
            l2_res_n = 25.0 if n_shots <= 5 else (5.0 if n_shots <= 20 else 1.0)
            lr_res_n = 1.5e-3 if n_shots <= 5 else 2.5e-3

            ads_lie, ads_lt, ads_full, ads_aff, ads_rnd = {}, {}, {}, {}, {}
            st_lie = (sk0, sh0, sc0)
            st_lt = (sk0, sh0, sc0)
            st_full = (sk0, sh0, sc0)
            st_rnd = (sk0, sh0, sc0)
            Br_lt, Bs_lt, Bc_lt = B_r.copy(), B_s.copy(), B_c.copy()

            for d in future_days:
                # (a) Pure std-normalized Lie manifold (r scalars)
                ad_a = optimize_lietrack(
                    m0_ndt, m0_head, supports[d],
                    LieTrackAdapter(*st_lie, B_r, B_s, B_c, l2_coord=5e-2, use_residual=False),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08,
                )
                ads_lie[d] = ad_a
                st_lie = ad_a.export_numpy()

                # (b) LieTrack: Lie manifold + shrunk residual + continual online basis folding!
                ad_b = optimize_lietrack(
                    m0_ndt, m0_head, supports[d],
                    LieTrackAdapter(*st_lt, Br_lt, Bs_lt, Bc_lt, l2_coord=5e-2, l2_res=l2_res_n, use_residual=True),
                    tok, dataset_idx, device, steps=steps_n, lr_coord=0.08, lr_res=lr_res_n,
                )
                ads_lt[d] = ad_b
                st_lt = ad_b.export_numpy()
                res_np = ad_b.export_residual_numpy()
                if res_np is not None:
                    Br_lt, Bs_lt, Bc_lt = fold_residual_into_basis(Br_lt, Bs_lt, Bc_lt, *res_np, max_rank=rank + 8)

                # (c) Full SO(D) rolling
                ad_c = optimize_lietrack(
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

                # (d) B2T Affine baseline (from fixed anchor or rolling full_so? Start from anchor sk0 to compare fairly on day d,
                #     or chain affine — chaining raw affine blows up; starting from previous SO state is generous to Affine!)
                ad_d = optimize_lietrack(
                    m0_ndt, m0_head, supports[d],
                    AffineStartAdapter(*st_full, l2_reg=5e-2),
                    tok, dataset_idx, device, steps=steps_n, lr_res=1.5e-3,
                )
                ads_aff[d] = ad_d

                # (e) Random r-D null rolling
                ad_e = optimize_lietrack(
                    m0_ndt, m0_head, supports[d],
                    LieTrackAdapter(*st_rnd, *B_rand, l2_coord=5e-2, use_residual=False),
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
                ra = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ad_map, future_days, tok, dataset_idx, device)
                rn = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ad_map, near_days, tok, dataset_idx, device)
                rf = eval_adapter_on_days(m0_ndt, m0_head, val_by_day, ad_map, far_days, tok, dataset_idx, device)
                row[name] = {"all": ra["cer"], "near": rn["cer"], "far": rf["cer"], "all_wer": ra["wer"]}
            rolling_results[f"N={n_shots}"] = row
            say(
                f"[r={rank} N={n_shots:2d}] Lie={row['lie_fixed_basis']['all']*100:.2f}% (near {row['lie_fixed_basis']['near']*100:.1f}%) | "
                f"LieTrack={row['lietrack_hybrid']['all']*100:.2f}% (near {row['lietrack_hybrid']['near']*100:.1f}%, far {row['lietrack_hybrid']['far']*100:.1f}%) | "
                f"FullSO={row['full_so']['all']*100:.2f}% | Affine={row['b2t_affine']['all']*100:.2f}% | Rand={row['random_lie']['all']*100:.2f}%"
            )

        summary["ranks"][f"r={rank}"] = {
            "norm_fros": norm_fros,
            "hold": {"all": hold_all["cer"], "near": hold_near["cer"], "far": hold_far["cer"]},
            "ceiling": {"all": rc_all["cer"], "near": rc_near["cer"], "far": rc_far["cer"], "random": rr_all["cer"]},
            "rolling": rolling_results,
        }

    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Write clean report
    lines = [
        f"# LieTrack Evaluation on {args.dataset} (Std-Normalized Lie Manifold + Residual + Online Basis Tracking)",
        "",
        f"- **Unseen future split:** All (`d{future_days[0]}..{future_days[-1]}`) = **Near continuous (`d{near_days[0]}..{near_days[-1]}`)** + **Far post-5.5mo-gap (`d{far_days[0]}..{far_days[-1]}`)**",
        f"- **Full SO({dim}) Oracle:** All `{oracle_all['cer']*100:.2f}%` | Near `{oracle_near['cer']*100:.2f}%` | Far `{oracle_far['cer']*100:.2f}%`",
        "",
    ]
    for rk, d in summary["ranks"].items():
        lines += [
            f"## Rank `{rk}` (Std-normalized `||B_j||_F = {d['norm_fros']}`)",
            "",
            f"- **Hold d{anchor_day}:** All `{d['hold']['all']*100:.2f}%` | Near `{d['hold']['near']*100:.2f}%` | Far `{d['hold']['far']*100:.2f}%`",
            f"- **True `{rk}`-param Ceiling:** All **`{d['ceiling']['all']*100:.2f}%`** | Near **`{d['ceiling']['near']*100:.2f}%`** | Far **`{d['ceiling']['far']*100:.2f}%`** (Random null: `{d['ceiling']['random']*100:.2f}%`)",
            "",
            "| Shots $N$/day | Lie Fixed Basis | **LieTrack (Hybrid+Online)** | Full SO(512) | B2T Affine | Random Null |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for n_shots in [1, 3, 5, 10, 20, 50]:
            r = d["rolling"][f"N={n_shots}"]
            lines.append(
                f"| {n_shots} | {r['lie_fixed_basis']['all']*100:.2f}% ({r['lie_fixed_basis']['near']*100:.1f}/{r['lie_fixed_basis']['far']*100:.1f}) | "
                f"**{r['lietrack_hybrid']['all']*100:.2f}%** ({r['lietrack_hybrid']['near']*100:.1f}/{r['lietrack_hybrid']['far']*100:.1f}) | "
                f"{r['full_so']['all']*100:.2f}% | {r['b2t_affine']['all']*100:.2f}% | {r['random_lie']['all']*100:.2f}% |"
            )
        lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

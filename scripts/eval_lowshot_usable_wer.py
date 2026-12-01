#!/usr/bin/env python
"""Audited clinical warm-start usable-WER low-shot recalibration benchmark (T15 & T12).

Evaluates realistic daily clinical recalibration starting from yesterday's calibrated model
(`prev_session`, built strictly causally from day d-1's training blocks):
  - k = 0: prev_session_zero_shot
  - Zero-label closed-form Bures-Wasserstein W2 optimal transport (raw spikes of k trials only):
      * w2_mean_only_0label (alpha=0, T=I, mean shift control)
      * w2_diag_a05_0label (per-channel diagonal mean+variance control)
      * w2_phys_a05_0label (physical array blocks: 4x128 T15 / 2x128 T12)
      * w2_full_a05_0label (full C x C covariance)
      * w2_shuf_a05_0label_p0..p4 (5 matched electrode-shuffled block permutations)
  - Frozen-decoder geometric input adapters (100 epochs, fp32 adapter, Table-11 aug off per harness):
      * ortho4x128_frozen (full-rank physical array rotation, exact harness adapter)
      * lr_so_r4_frozen (low-rank physical-array Lie rotation + shift/scale)
      * w2_plus_lr_so_r4_frozen (frozen W2 base + low-rank physical-array Lie rotation)
  - Matched fine-tuning controls (100 epochs, TRUE model.train() mode with Table-11 aug & dropout):
      * ft_lr8e4_fett_default (exact FETTUCCINE Appendix K recipe)
      * ft_lr3e4 (matched no-replay twin)
      * ft_lr1e4 (matched no-replay, no-W2 twin)
      * ft_lr3e5_lowlr (conservative low-LR FT)
      * ft_replay_lr3e4 (50/50 strictly-causal previous-session replay twin of ft_lr3e4)
      * ft_replay_lr1e4 (50/50 strictly-causal previous-session replay twin of ft_lr1e4)
      * w2_phys_plus_ft_lr1e4 (W2 pre-alignment twin of ft_lr1e4)
      * w2_phys_plus_ft_replay1e4 (W2 pre-alignment twin of ft_replay_lr1e4)

All audit blockers B1-B7 resolved:
  B1: Explicit model.train() + assert model.training before every fit batch.
  B2: Full deterministic RNG seeding (torch, cuda, numpy) per prev_state and (arm, k, day).
  B3: Common-budget day set computed up front and reported alongside explicit day lists & subsets.
  B4: Incremental per-trial JSONL predictions + per-arm JSON checkpoints for paired CIs / crash safety.
  B5: Matched no-replay / no-W2 twins; inert .mean() regularizers removed.
  B6: Complete run.json with git SHA, checkpoint SHA256, exact parameter counts, and day audit.
  B7: Explicit configurable --prev-lr (8e-4 for T15 Appendix K; 3e-4 for T12 harness).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT):
    if (cand / "bit_experiments").exists():
        sys.path.insert(0, str(cand))
        break
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import array_channel_groups, cosine_lr


def seed_everything(seed: int) -> None:
    s = int(seed) % (2**31 - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def stable_seed(*parts) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def snapshot_state(model) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if n.startswith("adapter.") or n.endswith((".a.weight", ".b.weight"))
    }


def trainable_param_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _spd_sqrt_and_invsqrt(mat: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.clip(vals, eps, None)
    sqrt_m = (vecs * np.sqrt(vals)) @ vecs.T
    invsqrt_m = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return sqrt_m, invsqrt_m


def compute_moments(train, ids: list[int]) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (mean [C], cov [C, C], n_frames) on valid timesteps."""
    chunks = [train.spikes(i).numpy().astype(np.float64) for i in ids]
    X = np.concatenate(chunks, axis=0)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
    return mu, cov, len(X)


def fit_block_w2_map(
    mu_ref: np.ndarray,
    cov_ref: np.ndarray,
    mu_cur: np.ndarray,
    cov_cur: np.ndarray,
    groups: list[np.ndarray],
    cur_weight: float = 0.5,
    ridge: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Gaussian Bures-Wasserstein W2 optimal transport map T per channel group.

    Maps x_cur -> (x_cur - mu_cur) @ T^T + mu_ref, where
    T = S_ref^{1/2} (S_ref^{1/2} S_blend S_ref^{1/2})^{-1/2} S_ref^{1/2},
    and S_blend = (1 - cur_weight) * S_ref + cur_weight * S_cur (cur_weight=0 => T=I, mean-only).
    """
    c = len(mu_ref)
    T = np.eye(c, dtype=np.float64)
    if cur_weight > 0.0:
        for g in groups:
            idx = np.asarray(g, dtype=int)
            sr = cov_ref[np.ix_(idx, idx)] + ridge * np.eye(len(idx))
            sc_raw = cov_cur[np.ix_(idx, idx)] + ridge * np.eye(len(idx))
            sc = (1.0 - cur_weight) * sr + cur_weight * sc_raw
            if len(idx) == 1:
                t_block = np.sqrt(sr / np.clip(sc, ridge, None))
            else:
                sr_half, _ = _spd_sqrt_and_invsqrt(sr, eps=ridge)
                mid = sr_half @ sc @ sr_half
                _, mid_inv_half = _spd_sqrt_and_invsqrt(mid, eps=ridge * ridge)
                t_block = sr_half @ mid_inv_half @ sr_half
            T[np.ix_(idx, idx)] = t_block
    bias = mu_ref - mu_cur @ T.T
    return T.astype(np.float32), bias.astype(np.float32)


class LowRankBlockSO(nn.Module):
    """Low-rank physical-array rotation R_m = exp(U_m V_m^T - V_m U_m^T) + shift/scale + optional W2 base.

    Runs in fp32 (disabling bf16 autocast) for parity with InputRecalibration.
    """

    def __init__(
        self,
        groups: list[np.ndarray],
        rank: int = 4,
        with_shift_scale: bool = True,
        base_T: np.ndarray | None = None,
        base_b: np.ndarray | None = None,
    ):
        super().__init__()
        self.groups = [torch.as_tensor(g, dtype=torch.long) for g in groups]
        self.rank = rank
        self.with_shift_scale = with_shift_scale
        c = sum(len(g) for g in groups)
        if base_T is not None:
            self.register_buffer("base_T", torch.from_numpy(base_T).float())
            self.register_buffer("base_b", torch.from_numpy(base_b).float())
        else:
            self.base_T = None
            self.base_b = None
        if rank > 0:
            self.u = nn.ParameterList([nn.Parameter(torch.zeros(len(g), rank)) for g in groups])
            self.v = nn.ParameterList([nn.Parameter(torch.randn(len(g), rank) * 0.01) for g in groups])
        else:
            self.u = nn.ParameterList()
            self.v = nn.ParameterList()
        if with_shift_scale:
            self.log_scale = nn.Parameter(torch.zeros(c))
            self.shift = nn.Parameter(torch.zeros(c))
        else:
            self.log_scale = None
            self.shift = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = x.float()
            if self.base_T is not None:
                y = y @ self.base_T.T + self.base_b
            if self.log_scale is not None:
                y = y * self.log_scale.exp() + self.shift
            if self.rank > 0:
                out = y.clone()
                for g, u, v in zip(self.groups, self.u, self.v):
                    idx = g.to(y.device)
                    k = u.float() @ v.float().T - v.float() @ u.float().T
                    r = torch.linalg.matrix_exp(k)
                    out[..., idx] = y[..., idx] @ r.T
                y = out
            return y.to(x.dtype)


def fit_epochs(
    model,
    tokenizer,
    train,
    ids: list[int],
    lr: float,
    epochs: int,
    batch_size: int,
    micro_batch_size: int,
    seed: int,
    day: int,
    device: torch.device,
    replay_ids: list[int] | None = None,
    obs_transform: tuple[np.ndarray, np.ndarray] | None = None,
    weight_decay: float = 0.1,
    min_lr: float = 1e-5,
) -> None:
    if not ids:
        return
    if obs_transform is not None:
        T_np, b_np = obs_transform
        T_t, b_t = torch.from_numpy(T_np).float(), torch.from_numpy(b_np).float()
        xs = [train.spikes(i).float() @ T_t.T + b_t for i in ids]
    else:
        xs = [train.spikes(i) for i in ids]
    ys = fd.tokenize([train.reference(i) for i in ids], tokenizer)
    rep_xs = [train.spikes(i) for i in replay_ids] if replay_ids else []
    rep_ys = fd.tokenize([train.reference(i) for i in replay_ids], tokenizer) if replay_ids else []
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # B1 FIX: Explicitly enforce train mode (restores Table-11 augmentation + adapter/LoRA dropout!).
    model.train()
    assert model.training, "fit_epochs must run in model.train() mode"

    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = cosine_lr(epoch, epochs, lr, min_lr)
        rng = np.random.default_rng([seed, day, epoch])
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), batch_size):
            batch = order[start : start + batch_size]
            b_xs = [xs[i] for i in batch]
            b_ys = [ys[i] for i in batch]
            if rep_xs:
                # 50/50 strictly-causal replay mix from yesterday's training trials.
                r_idx = rng.integers(0, len(rep_xs), size=len(batch))
                b_xs = b_xs + [rep_xs[i] for i in r_idx]
                b_ys = b_ys + [rep_ys[i] for i in r_idx]
            model.train()
            assert model.training
            opt.zero_grad(set_to_none=True)
            total = len(b_xs)
            for lo in range(0, total, micro_batch_size):
                hi = min(lo + micro_batch_size, total)
                with fd.autocast(device):
                    loss = model.loss([t.to(device) for t in b_xs[lo:hi]], b_ys[lo:hi], tokenizer.prefix_tokens)
                    loss = loss * ((hi - lo) / total)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            opt.step()


def subset_metrics(per_day_rows: dict[int, list[dict]], subset_days: list[int]) -> dict:
    rows = []
    present = []
    for d in subset_days:
        if d in per_day_rows:
            rows.extend(per_day_rows[d])
            present.append(d)
    if not rows:
        return {"days": [], "wer": None, "cer": None, "word_edits": 0, "words": 0, "trials": 0}
    m = fd.metrics(rows)
    return {"days": present, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cohort", choices=("fettuccine5", "all_future"), default="all_future")
    ap.add_argument("--budgets", nargs="+", default=["5", "10", "15", "20", "30", "50"])
    ap.add_argument("--epochs", type=int, default=100, help="Match FETTUCCINE Appendix K / main harness")
    ap.add_argument("--prev-epochs", type=int, default=100)
    ap.add_argument("--prev-lr", type=float, default=8e-4, help="8e-4 for T15 Appendix K; 3e-4 for T12")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--n-shuffles", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False

    args.out.mkdir(parents=True, exist_ok=True)
    pred_path = args.out / "predictions.jsonl"
    pred_path.write_text("")  # fresh run

    device = torch.device(args.device)
    checkpoint, _ = fd.load_checkpoint(args.checkpoint)
    split = checkpoint["manifest"]
    model, tokenizer = fd.load_model(args.checkpoint.parent)
    model.to(device)
    base_state = checkpoint["model"]

    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        fd.verify_manifest(train, val, split)
        if args.device == "cuda":
            train.preload()
            val.preload()

        past_days = sorted(split["past"])
        all_future = sorted(d for d in train.dates if d not in set(past_days))
        days = all_future[:5] if args.cohort == "fettuccine5" else all_future

        # B3 FIX: Audit pools and compute common_budget_days up front!
        pools = {d: fd.calibration_pool(train, val, d) for d in days}
        max_req_k = max((int(k) for k in args.budgets if k != "all"), default=0)
        common_days = [d for d in days if pools[d][1] and len(pools[d][0]) >= max_req_k]
        # Development (days 34..38) vs confirmatory (days 39..44) on T15; all common on T12.
        dev_days = [d for d in common_days if d in range(34, 39)] if train.in_channels == 512 else []
        conf_days = [d for d in common_days if d >= 39] if train.in_channels == 512 else []

        day_audit = {
            str(d): {
                "date": train.dates[d],
                "available_earlier": len(pools[d][0]),
                "scoring_trials": len(pools[d][1]),
                "in_common_budget_days": d in common_days,
            }
            for d in days
        }
        print(
            f"[usable] dataset={train.dataset} C={model.in_channels} cohort={args.cohort} "
            f"days={days} common_days={common_days} prev_lr={args.prev_lr} epochs={args.epochs}",
            flush=True,
        )

        # Channel group structures
        groups_phys = [np.asarray(g, dtype=int) for g in array_channel_groups(model.in_channels)]
        groups_full = [np.arange(model.in_channels, dtype=int)]
        groups_diag = [np.array([i], dtype=int) for i in range(model.in_channels)]
        half = model.in_channels // 2
        shuffle_group_sets = []
        for p_idx in range(args.n_shuffles):
            rng_s = np.random.default_rng(stable_seed(args.seed, "w2_shuf", p_idx))
            perm_elec = rng_s.permutation(half)
            shuffle_group_sets.append(
                [np.concatenate([perm_elec[i : i + 64], perm_elec[i : i + 64] + half]) for i in range(0, half, 64)]
            )

        # Build strictly-causal sequential prev_session models + reference covariance moments
        prev_states: dict[int, dict] = {days[0]: base_state}
        prev_trial_ids: dict[int, list[int]] = {days[0]: sorted(train.indices([past_days[-1]]))}
        ref_moments: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        ref_moments[days[0]] = compute_moments(train, sorted(train.indices(past_days[-3:])))

        for i, day in enumerate(days):
            if i + 1 < len(days):
                all_train_day = sorted(train.indices([day]), key=lambda idx: (train.blocks[idx], train.trials[idx]))
                seed_everything(stable_seed(args.seed, "prev_state", day))
                fd.restore(model, prev_states[day])
                model.configure("fettuccine_finetune", "auto", shuffle_seed=args.seed)
                fit_epochs(
                    model, tokenizer, train, all_train_day, args.prev_lr, args.prev_epochs,
                    args.batch_size, args.micro_batch_size, args.seed, day, device,
                )
                prev_states[days[i + 1]] = snapshot_state(model)
                prev_trial_ids[days[i + 1]] = all_train_day
                ref_moments[days[i + 1]] = compute_moments(train, all_train_day)
                print(
                    f"[prev] cached prev_session from day {day} ({len(all_train_day)} trials, lr={args.prev_lr}) "
                    f"for day {days[i+1]}",
                    flush=True,
                )

        # B6: Write run.json immediately with provenance, git SHA, checkpoint hash, day audit
        run_meta = {
            "git_sha": git_sha(),
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "dataset": train.dataset,
            "in_channels": int(model.in_channels),
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "days": days,
            "common_budget_days": common_days,
            "dev_days": dev_days,
            "confirmatory_days": conf_days,
            "day_audit": day_audit,
            "arm_param_counts": {},
        }
        (args.out / "run.json").write_text(json.dumps(run_meta, indent=2))

        results: list[dict] = []

        def flush_outputs() -> None:
            (args.out / "run.json").write_text(json.dumps(run_meta, indent=2))
            (args.out / "usable_wer_results.json").write_text(json.dumps(results, indent=2))
            fields = ["arm", "k", "mean_cal_min", "wer_common", "cer_common", "wer_all", "cer_all",
                      "wer_dev", "wer_conf", "n_days_common", "n_days_all", "trainable_params"]
            with (args.out / "usable_wer_results.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in results:
                    w.writerow({fld: r.get(fld) for fld in fields})

        def append_predictions(arm_name: str, k: str, day: int, rows: list[dict]) -> None:
            with pred_path.open("a") as f:
                for row in rows:
                    rec = {"arm": arm_name, "k": k, "day": day, "date": train.dates[day], **row}
                    f.write(json.dumps(rec) + "\n")

        # Score k=0 prev_session_zero_shot
        z_by_day: dict[int, list[dict]] = {}
        z_day_wer, z_day_metrics = {}, {}
        for day in days:
            _, scoring = pools[day]
            if not scoring:
                continue
            seed_everything(stable_seed(args.seed, "prev_session_zero_shot", "0", day))
            fd.restore(model, prev_states[day])
            model.configure("zero_shot", "auto", shuffle_seed=args.seed)
            dr = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
            z_by_day[day] = dr
            append_predictions("prev_session_zero_shot", "0", day, dr)
            dm = fd.metrics(dr)
            z_day_wer[str(day)] = dm["wer"]
            z_day_metrics[str(day)] = dm

        m_common = subset_metrics(z_by_day, common_days)
        m_all = subset_metrics(z_by_day, days)
        m_dev = subset_metrics(z_by_day, dev_days)
        m_conf = subset_metrics(z_by_day, conf_days)
        run_meta["arm_param_counts"]["prev_session_zero_shot"] = 0
        rec0 = {
            "arm": "prev_session_zero_shot",
            "k": "0",
            "mean_cal_min": 0.0,
            "wer_common": m_common["wer"],
            "cer_common": m_common["cer"],
            "wer_all": m_all["wer"],
            "cer_all": m_all["cer"],
            "wer_dev": m_dev["wer"],
            "wer_conf": m_conf["wer"],
            "n_days_common": len(m_common["days"]),
            "n_days_all": len(m_all["days"]),
            "days_common": m_common["days"],
            "days_all": m_all["days"],
            "trainable_params": 0,
            "per_day_wer": z_day_wer,
            "per_day_metrics": z_day_metrics,
        }
        results.append(rec0)
        flush_outputs()
        print(
            f"[k=  0] {'prev_session_zero_shot':28s} common={m_common['wer']*100:5.1f}% "
            f"(dev={m_dev['wer']*100 if m_dev['wer'] is not None else -1:4.1f}% "
            f"conf={m_conf['wer']*100 if m_conf['wer'] is not None else -1:4.1f}%) | "
            + " ".join(f"d{d}:{w*100:.1f}%" for d, w in z_day_wer.items()),
            flush=True,
        )

        def run_arm(arm_name: str, k: str, fn) -> None:
            by_day: dict[int, list[dict]] = {}
            mins_common: list[float] = []
            pday, pcounts = {}, {}
            n_params = None
            for day in days:
                earlier, scoring = pools[day]
                if not scoring:
                    continue
                obs = fd.select_budget(earlier, k, args.seed, day, "prefix")
                if obs is None:
                    continue
                if day in common_days:
                    mins_common.append(float(np.diff(train.offsets)[obs].sum() / 3000.0))
                seed_everything(stable_seed(args.seed, arm_name, k, day))
                fd.restore(model, prev_states[day])
                p_cnt = fn(day, obs)
                if n_params is None:
                    n_params = int(p_cnt)
                dr = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                by_day[day] = dr
                append_predictions(arm_name, k, day, dr)
                dm = fd.metrics(dr)
                pday[str(day)] = dm["wer"]
                pcounts[str(day)] = dm

            mc = subset_metrics(by_day, common_days)
            ma = subset_metrics(by_day, days)
            md = subset_metrics(by_day, dev_days)
            mf = subset_metrics(by_day, conf_days)
            run_meta["arm_param_counts"][arm_name] = int(n_params or 0)
            rec = {
                "arm": arm_name,
                "k": k,
                "mean_cal_min": float(np.mean(mins_common)) if mins_common else 0.0,
                "wer_common": mc["wer"],
                "cer_common": mc["cer"],
                "wer_all": ma["wer"],
                "cer_all": ma["cer"],
                "wer_dev": md["wer"],
                "wer_conf": mf["wer"],
                "n_days_common": len(mc["days"]),
                "n_days_all": len(ma["days"]),
                "days_common": mc["days"],
                "days_all": ma["days"],
                "trainable_params": int(n_params or 0),
                "per_day_wer": pday,
                "per_day_metrics": pcounts,
            }
            results.append(rec)
            flush_outputs()
            print(
                f"[k={k:>3s} ({rec['mean_cal_min']:4.1f}m)] {arm_name:28s} common={mc['wer']*100:5.1f}% "
                f"(dev={md['wer']*100 if md['wer'] is not None else -1:4.1f}% "
                f"conf={mf['wer']*100 if mf['wer'] is not None else -1:4.1f}%) | "
                + " ".join(f"d{d}:{w*100:.1f}%" for d, w in pday.items()),
                flush=True,
            )

        for k in args.budgets:
            # 1) ZERO-LABEL CLOSED-FORM W2 OPTIMAL TRANSPORT + MEAN-ONLY & DIAGONAL & 5x SHUFFLED CONTROLS
            w2_specs = [
                ("w2_mean_only_0label", groups_phys, 0.0),
                ("w2_diag_a05_0label", groups_diag, 0.5),
                ("w2_phys_a05_0label", groups_phys, 0.5),
                ("w2_full_a05_0label", groups_full, 0.5),
            ]
            for p_idx, grp_s in enumerate(shuffle_group_sets):
                w2_specs.append((f"w2_shuf_a05_0label_p{p_idx}", grp_s, 0.5))

            for w2_name, grp, cw in w2_specs:
                def _w2(day, obs, grp=grp, cw=cw):
                    mu_r, cov_r, _ = ref_moments[day]
                    mu_c, cov_c, _ = compute_moments(train, obs)
                    T, b = fit_block_w2_map(mu_r, cov_r, mu_c, cov_c, grp, cur_weight=cw, ridge=0.05)
                    model.configure("zero_shot", "off", shuffle_seed=args.seed)
                    model.pre_adapter = LowRankBlockSO(grp, rank=0, with_shift_scale=False, base_T=T, base_b=b).to(device)
                    return 0
                run_arm(w2_name, k, _w2)

            # 2) FROZEN-DECODER GEOMETRIC INPUT ADAPTERS (100 ep, fp32)
            def _ortho_full(day, obs):
                model.configure("ortho4x128", "auto", shuffle_seed=args.seed)
                n_p = trainable_param_count(model)
                fit_epochs(
                    model, tokenizer, train, obs, 1e-3, args.epochs, args.batch_size,
                    args.micro_batch_size, args.seed, day, device, weight_decay=0.0,
                )
                return n_p
            run_arm("ortho4x128_frozen", k, _ortho_full)

            for name, rank, lr, use_w2 in (
                ("lr_so_r4_frozen", 4, 1e-3, False),
                ("w2_plus_lr_so_r4_frozen", 4, 1e-3, True),
            ):
                def _lrso(day, obs, rank=rank, lr=lr, use_w2=use_w2):
                    T = b = None
                    if use_w2:
                        mu_r, cov_r, _ = ref_moments[day]
                        mu_c, cov_c, _ = compute_moments(train, obs)
                        T, b = fit_block_w2_map(mu_r, cov_r, mu_c, cov_c, groups_phys, cur_weight=0.5, ridge=0.05)
                    model.configure("ortho4x128", "auto", shuffle_seed=args.seed)
                    model.pre_adapter = LowRankBlockSO(
                        groups_phys, rank=rank, with_shift_scale=True, base_T=T, base_b=b,
                    ).to(device)
                    n_p = trainable_param_count(model)
                    fit_epochs(
                        model, tokenizer, train, obs, lr, args.epochs, args.batch_size,
                        args.micro_batch_size, args.seed, day, device, weight_decay=0.01,
                    )
                    return n_p
                run_arm(name, k, _lrso)

            # 3) MATCHED FINE-TUNING CONTROLS (100 ep, TRUE model.train() with Table-11 aug + dropout)
            for name, lr, use_replay, use_w2 in (
                ("ft_lr8e4_fett_default", 8e-4, False, False),
                ("ft_lr3e4", 3e-4, False, False),
                ("ft_lr1e4", 1e-4, False, False),
                ("ft_lr3e5_lowlr", 3e-5, False, False),
                ("ft_replay_lr3e4", 3e-4, True, False),
                ("ft_replay_lr1e4", 1e-4, True, False),
                ("w2_phys_plus_ft_lr1e4", 1e-4, False, True),
                ("w2_phys_plus_ft_replay1e4", 1e-4, True, True),
            ):
                def _ft(day, obs, lr=lr, use_replay=use_replay, use_w2=use_w2):
                    model.configure("fettuccine_finetune", "auto", shuffle_seed=args.seed)
                    n_p = trainable_param_count(model)
                    obs_tf = None
                    if use_w2:
                        mu_r, cov_r, _ = ref_moments[day]
                        mu_c, cov_c, _ = compute_moments(train, obs)
                        T, b = fit_block_w2_map(mu_r, cov_r, mu_c, cov_c, groups_phys, cur_weight=0.5, ridge=0.05)
                        obs_tf = (T, b)
                    rep = prev_trial_ids[day] if use_replay else None
                    fit_epochs(
                        model, tokenizer, train, obs, lr, args.epochs, args.batch_size,
                        args.micro_batch_size, args.seed, day, device,
                        replay_ids=rep, obs_transform=obs_tf,
                    )
                    if obs_tf is not None:
                        model.pre_adapter = LowRankBlockSO(
                            groups_phys, rank=0, with_shift_scale=False, base_T=obs_tf[0], base_b=obs_tf[1],
                        ).to(device)
                    return n_p
                run_arm(name, k, _ft)

        print("USABLE_WER_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()

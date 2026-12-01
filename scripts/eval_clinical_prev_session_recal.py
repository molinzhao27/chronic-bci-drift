#!/usr/bin/env python
"""Clinical warm-start recalibration benchmark:
1) Reproduce FETTUCCINE Appendix K (Table 12 & 13: lr=8e-4, k=all) on T15 days 34-38 (+ tail2025).
2) Starting from each day's previous-session calibrated model (real daily clinical deployment),
   compare how many daily calibration sentences k (0, 5, 10, 15, 20, 30, 50) each method
   needs to hit usable WER (<10% / <15%), including fair lower-LR sweeps for FETTUCCINE finetuning.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT):
    if (cand / "bit_experiments").exists():
        sys.path.insert(0, str(cand))
        break
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import cosine_lr


def snapshot_state(model) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if n.startswith("adapter.") or n.endswith((".a.weight", ".b.weight"))
    }


def fit_epochs(model, tokenizer, train, ids, lr, epochs, batch_size, micro_batch_size, seed, day, device,
               eval_data=None, scoring=None, max_tokens=96, weight_decay=0.1, min_lr=1e-5):
    if not ids:
        return []
    xs = [train.spikes(i) for i in ids]
    ys = fd.tokenize([train.reference(i) for i in ids], tokenizer)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    curve = []
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = cosine_lr(epoch, epochs, lr, min_lr)
        order = np.random.default_rng([seed, day, epoch]).permutation(len(ids))
        for start in range(0, len(ids), batch_size):
            batch = order[start:start + batch_size]
            fd.train_batch(model, opt, [xs[i] for i in batch], [ys[i] for i in batch],
                           tokenizer.prefix_tokens, micro_batch_size, device)
        if eval_data is not None and scoring and (epoch + 1) in (5, 10, 20, 40, 60, 80, 100):
            rows = fd.predictions(model, tokenizer, eval_data, scoring, micro_batch_size, device, max_tokens)
            curve.append({"epoch": epoch + 1, **fd.metrics(rows)})
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cohort", choices=("fettuccine5", "all_future"), default="fettuccine5")
    ap.add_argument("--budgets", nargs="+", default=["0", "5", "10", "15", "20", "30", "50"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--prev-lr", type=float, default=8e-4, help="FETTUCCINE Appendix K Stage-2 LR")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    args.out.mkdir(parents=True, exist_ok=True)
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

        past_days = set(split["past"])
        all_future = sorted(d for d in train.dates if d not in past_days)
        days = all_future[:5] if args.cohort == "fettuccine5" else all_future
        print(f"[clinical] cohort={args.cohort} days={days} dates={[train.dates[d] for d in days]}", flush=True)

        # Step 1: Exact FETTUCCINE Table 12/13 reproduction (k=all, lr=8e-4) + cache sequential prev_session states
        prev_states: dict[int, dict] = {days[0]: base_state}
        t12_rows = []
        for i, day in enumerate(days):
            earlier, scoring = fd.calibration_pool(train, val, day)
            all_train_day = sorted(train.indices([day]), key=lambda idx: (train.blocks[idx], train.trials[idx]))
            # 1a) Single-session FETTUCCINE reproduction from base_state (Table 12)
            fd.restore(model, base_state)
            model.configure("fettuccine_finetune", "auto", shuffle_seed=args.seed)
            z_rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
            z_m = fd.metrics(z_rows)
            curve = fit_epochs(model, tokenizer, train, earlier, args.prev_lr, args.epochs,
                               args.batch_size, args.micro_batch_size, args.seed, day, device,
                               eval_data=val, scoring=scoring, max_tokens=args.max_tokens)
            ep100_rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
            ep100_m = fd.metrics(ep100_rows)
            best_pt = min(curve, key=lambda c: c["wer"]) if curve else {"epoch": 100, **ep100_m}
            ep5_wer = next((c["wer"] for c in curve if c["epoch"] == 5), None)
            ep20_wer = next((c["wer"] for c in curve if c["epoch"] == 20), None)

            # 1b) Score prev_session_zero_shot (Table 13) and advance sequential prev_state using all_train_day (strictly < days[i+1])
            fd.restore(model, prev_states[day])
            model.configure("fettuccine_finetune", "auto", shuffle_seed=args.seed)
            pz_rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
            pz_m = fd.metrics(pz_rows)
            if i + 1 < len(days):
                fit_epochs(model, tokenizer, train, all_train_day, args.prev_lr, args.epochs,
                           args.batch_size, args.micro_batch_size, args.seed, day, device)
                prev_states[days[i + 1]] = snapshot_state(model)

            rec = {
                "day": day, "date": train.dates[day], "earlier_n": len(earlier), "val_n": len(scoring),
                "cal_min_all": float(np.diff(train.offsets)[earlier].sum() / 3000.0),
                "zero_shot_wer": z_m["wer"], "prev_session_zero_shot_wer": pz_m["wer"],
                "ssft_ep5_wer": ep5_wer, "ssft_ep20_wer": ep20_wer,
                "ssft_ep100_wer": ep100_m["wer"], "ssft_best_wer": best_pt["wer"], "ssft_best_ep": best_pt["epoch"],
            }
            t12_rows.append(rec)
            print(
                f"[repro] day={day} ({train.dates[day]}) n_cal={len(earlier)} "
                f"zero={z_m['wer']*100:.1f}% prev_zero={pz_m['wer']*100:.1f}% "
                f"ep5={ep5_wer*100:.1f}% ep20={ep20_wer*100:.1f}% ep100={ep100_m['wer']*100:.1f}% best={best_pt['wer']*100:.1f}%@ep{best_pt['epoch']}",
                flush=True,
            )

        (args.out / "table12_13_repro.json").write_text(json.dumps(t12_rows, indent=2))

        # Step 2: Clinical Warm-Start Showdown (starting from prev_states[day], adapt on k sentences TODAY)
        arms = [
            ("ft_lr8e4", "fettuccine_finetune", 8e-4),
            ("ft_lr3e4", "fettuccine_finetune", 3e-4),
            ("ft_lr1e4", "fettuccine_finetune", 1e-4),
            ("ft_lr3e5", "fettuccine_finetune", 3e-5),
            ("lora_lr3e4", "lora_only", 3e-4),
            ("ortho4x128_lr3e4", "ortho4x128", 3e-4),
            ("ortho4x128_lr1e3", "ortho4x128", 1e-3),
            ("ortho4x128_lr3e3", "ortho4x128", 3e-3),
            ("ss_ortho4x128_lr1e3", "shift_scale_ortho4x128", 1e-3),
            ("ss_ortho4x128_lr3e3", "shift_scale_ortho4x128", 3e-3),
            ("ortho_shuf_lr1e3", "ortho4x128_shuffled", 1e-3),
            ("block_affine_lr3e4", "block_affine4x128", 3e-4),
            ("affine_lr3e4", "affine", 3e-4),
            ("shift_scale_lr1e3", "shift_scale", 1e-3),
        ]

        results = []
        z0_rows, z0_per_day = [], {}
        for day in days:
            _, scoring = fd.calibration_pool(train, val, day)
            fd.restore(model, prev_states[day])
            model.configure("zero_shot", "auto", shuffle_seed=args.seed)
            day_rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
            z0_rows.extend(day_rows)
            z0_per_day[str(day)] = fd.metrics(day_rows)["wer"]
        z0_m = fd.metrics(z0_rows)
        print(f"[warm] k=  0 ( 0.0m) {'prev_session_zero_shot':22s} pooled={z0_m['wer']*100:5.1f}% | " +
              " ".join(f"d{d}:{w*100:.1f}%" for d, w in z0_per_day.items()), flush=True)
        results.append({"arm": "prev_session_zero_shot", "condition": "zero_shot", "lr": 0.0, "k": "0",
                        "mean_cal_min": 0.0, "trials": len(z0_rows), "wer": z0_m["wer"], "cer": z0_m["cer"],
                        "per_day_wer": z0_per_day})

        for k in [b for b in args.budgets if b != "0"]:
            for arm_name, cond, lr in arms:
                all_rows, cal_mins, per_day_wers = [], [], {}
                for day in days:
                    earlier, scoring = fd.calibration_pool(train, val, day)
                    obs = fd.select_budget(earlier, k, args.seed, day, "prefix")
                    if obs is None:
                        continue
                    fd.restore(model, prev_states[day])
                    model.configure(cond, "auto", shuffle_seed=args.seed)
                    if obs:
                        fit_epochs(model, tokenizer, train, obs, lr, args.epochs,
                                   args.batch_size, args.micro_batch_size, args.seed, day, device)
                        cal_mins.append(float(np.diff(train.offsets)[obs].sum() / 3000.0))
                    else:
                        cal_mins.append(0.0)
                    day_rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                    all_rows.extend(day_rows)
                    per_day_wers[str(day)] = fd.metrics(day_rows)["wer"]
                m = fd.metrics(all_rows)
                rec = {
                    "arm": arm_name, "condition": cond, "lr": lr, "k": k,
                    "mean_cal_min": float(np.mean(cal_mins)) if cal_mins else 0.0,
                    "trials": len(all_rows), "wer": m["wer"], "cer": m["cer"],
                    "per_day_wer": per_day_wers,
                }
                results.append(rec)
                day_str = " ".join(f"d{d}:{w*100:.1f}%" for d, w in per_day_wers.items())
                print(f"[warm] k={k:>3s} ({rec['mean_cal_min']:4.1f}m) {arm_name:22s} pooled={m['wer']*100:5.1f}% | {day_str}", flush=True)

        (args.out / "clinical_warm_start.json").write_text(json.dumps(results, indent=2))
        with (args.out / "clinical_warm_start.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["arm", "condition", "lr", "k", "mean_cal_min", "trials", "wer", "cer"])
            w.writeheader()
            for r in results:
                w.writerow({k: r[k] for k in w.fieldnames})
        print("CLINICAL_WARM_START_DONE", flush=True)


if __name__ == "__main__":
    main()

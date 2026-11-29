#!/usr/bin/env python
"""Score a Stage-2 prediction CSV against the selected participant's cache split."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import paper_metrics as pm
from bit_experiments.joint_data import DATASETS, DEFAULT_CACHES
from bit_experiments.textmetrics import cer, normalize, wer


def reference_sets(cache, participant):
    if cache.attrs.get("dataset") != DATASETS[participant]:
        raise ValueError(f"{cache.filename}: expected {DATASETS[participant]} cache")
    return cache["train/sentence"].asstr()[:].tolist(), cache["val/sentence"].asstr()[:].tolist()


def build_report(args):
    pred = pm.load_predictions_csv(args.pred_csv)
    participant = args.dataset
    other = "t12" if participant == "t15" else "t15"
    with h5py.File(args.cache or DEFAULT_CACHES[participant], "r") as cache:
        train, val = reference_sets(cache, participant)
        split_refs = val if args.split == "val" else cache["test/sentence"].asstr()[:]
        split_days = cache[f"{args.split}/day_idx"][:]
        if len(split_days) != len(split_refs):
            raise ValueError("cache day indices and split references differ in length")
        days = []
        for i, ref in zip(pred.trial_ids, pred.refs, strict=True):
            if i >= len(split_refs) or normalize(ref) != normalize(split_refs[i]):
                raise ValueError(f"reference mismatch for {participant}/{args.split} at trial {i}")
            days.append(split_days[i])

    other_refs = None
    other_path = args.other_cache or DEFAULT_CACHES[other]
    if args.other_cache is not None or other_path.exists():
        with h5py.File(other_path, "r") as cache:
            other_train, other_val = reference_sets(cache, other)
        other_refs = other_train + other_val

    report = {
        "dataset": participant, "split": args.split, "csv_sha256": {"prediction": pred.sha256},
        "overall": pm.compute_overall_metrics(pred.refs, pred.hyps),
        "novel_words": pm.compute_novel_word_metrics(pred.refs, pred.hyps, train),
        "seen_unseen": pm.compute_seen_unseen_breakdown(pred.refs, pred.hyps, train, other_refs, val_refs=val),
        "session_drift": pm.compute_session_drift_breakdown(pred.refs, pred.hyps, days),
    }
    if args.baseline_csv:
        baseline = pm.load_predictions_csv(args.baseline_csv)
        report["csv_sha256"]["baseline"] = baseline.sha256
        report["paired_bootstrap"] = {
            "direction": "prediction_minus_baseline", "units": "fraction", "seed": args.seed, "n_boot": args.n_boot,
            **{name: pm.paired_bootstrap_delta(pred.refs, baseline, pred, metric, args.n_boot, args.seed)
               for name, metric in (("wer", wer), ("cer", cer))},
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pred-csv", type=Path, required=True)
    parser.add_argument("--baseline-csv", type=Path)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--cache", type=Path, help="Participant cache with split sentences and chronological day_idx")
    parser.add_argument("--other-cache", type=Path, help="Other participant cache (default used when present)")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.split == "test":
        if not args.allow_test:
            parser.error("--split test requires explicit --allow-test")
        logging.warning("Evaluating locked test split for %s (--allow-test)", args.dataset)
    for path in (args.pred_csv, args.baseline_csv):
        if path:
            prefix = path.stem.lower().split("_", 1)[0]
            if prefix in {"val", "test"} and prefix != args.split:
                parser.error(f"{path.name} disagrees with --split {args.split}")
    if args.n_boot < 1 or args.seed < 0:
        parser.error("--n-boot must be positive and --seed nonnegative")
    inputs = [args.pred_csv, args.baseline_csv, args.cache, args.other_cache, *DEFAULT_CACHES.values()]
    if any(path and path.resolve() == args.out_json.resolve() for path in inputs):
        parser.error("--out-json must differ from input paths")
    try:
        report = build_report(args)
        payload = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_json.parent) as directory:
        temporary = Path(directory) / "report.json"
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(args.out_json)


if __name__ == "__main__":
    main()

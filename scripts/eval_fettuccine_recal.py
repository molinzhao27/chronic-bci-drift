#!/usr/bin/env python
"""Compare input recalibrators and FETTUCCINE finetuning on a checkpoint's held-out sessions."""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import CONDITIONS, cosine_lr
from bit_experiments.textmetrics import char_errors, word_errors


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--checkpoint", type=Path, required=True, help="BEST.pt beside the saved backbone/")
    p.add_argument("--out", type=Path, required=True)
    fd.split_arguments(p)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--regimes", nargs="+", choices=("supervised", "unsup"), default=["supervised", "unsup"])
    p.add_argument("--budgets", nargs="+", default=["0", "5", "10", "20", "50", "all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--adapt-epochs", type=int, default=100, help="Fixed supervised epochs, Appendix K")
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--batch-size", type=int, default=16, help="Supervised effective batch or online chunk size")
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--confidence", type=float, default=-1., help="Minimum mean lexical-token log probability (nats)")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--n-boot", type=int, default=10_000, help="Paired session-cluster bootstrap draws")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def optimizer_for(model, lr):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.1)


def fit_supervised(model, tokenizer, train, ids, args, seed, day, device):
    if not ids:
        return
    xs = [train.spikes(i) for i in ids]
    ys = fd.tokenize([train.reference(i) for i in ids], tokenizer)
    optimizer = optimizer_for(model, args.lr)
    for epoch in range(args.adapt_epochs):
        optimizer.param_groups[0]["lr"] = cosine_lr(epoch, args.adapt_epochs, args.lr, 1e-5)
        order = np.random.default_rng([seed, day, epoch]).permutation(len(ids))
        for start in range(0, len(ids), args.batch_size):
            batch = order[start:start + args.batch_size]
            fd.train_batch(model, optimizer, [xs[i] for i in batch], [ys[i] for i in batch],
                           tokenizer.prefix_tokens, args.micro_batch_size, device)


def adapt_online(model, optimizer, read_spikes, ids, tokenizer, args, device):
    """One causal pass, in block/trial order. This interface cannot access a reference."""
    accepted = []
    for start in range(0, len(ids), args.batch_size):
        chunk = ids[start:start + args.batch_size]
        xs = [read_spikes(i) for i in chunk]
        features, pseudo = [], []
        for lo in range(0, len(xs), args.micro_batch_size):
            batch = xs[lo:lo + args.micro_batch_size]
            with fd.autocast(device):
                results = model.greedy([x.to(device) for x in batch], tokenizer.prefix_tokens, args.max_tokens)
            for j, (x, result) in enumerate(zip(batch, results, strict=True)):
                if result.complete and result.tokens and result.mean_logprob >= args.confidence:
                    features.append(x)
                    pseudo.append(result.tokens + [tokenizer.eos_token_id])
                    accepted.append(chunk[lo + j])
        if pseudo:
            fd.train_batch(model, optimizer, features, pseudo, tokenizer.prefix_tokens, args.micro_batch_size, device)
    return accepted


def paired_stats(candidate, baseline, n_boot):
    """Average paired trial edit counts over seeds, then resample whole physical sessions."""
    if candidate.keys() != baseline.keys() or not candidate:
        raise ValueError("Paired conditions must have matching seeds")
    keys = None
    counts = []
    refs = None
    for seed in sorted(candidate):
        left = {(r["day"], r["trial_id"]): r for r in candidate[seed]}
        right = {(r["day"], r["trial_id"]): r for r in baseline[seed]}
        if len(left) != len(candidate[seed]) or len(right) != len(baseline[seed]) or left.keys() != right.keys():
            raise ValueError("Unpaired or duplicate scoring trials")
        if keys is None:
            keys = sorted(left)
            refs = [left[k]["ref"] for k in keys]
        if sorted(left) != keys or any([rows[k]["ref"] for k in keys] != refs for rows in (left, right)):
            raise ValueError("Mismatched paired trials/references across seeds")
        totals = defaultdict(lambda: np.zeros((2, 2)))
        for key in keys:
            for j, measure in enumerate((word_errors, char_errors)):
                a, denom = measure(left[key]["ref"], left[key]["hyp"])
                b, _ = measure(right[key]["ref"], right[key]["hyp"])
                totals[key[0]][j] += (a - b, denom)
        counts.append([totals[d] for d in sorted(totals)])
    sessions = np.mean(counts, axis=0)
    n = len(sessions)
    rng = np.random.default_rng(42)
    draws = rng.integers(n, size=(n_boot, n))
    if n <= 16:
        signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    else:
        signs = rng.choice([-1, 1], size=(n_boot, n))
    result = dict(days=n, trials=len(keys), seeds=len(counts), bootstrap_draws=n_boot)
    for j, metric in enumerate(("wer", "cer")):
        delta, denom = sessions[:, j].T
        rate = delta / np.maximum(denom, 1)
        bootstrap = delta[draws].sum(1) / np.maximum(denom[draws].sum(1), 1)
        extreme = (np.abs(signs @ rate) >= abs(rate.sum()) - 1e-12).sum()
        result[metric] = dict(pooled_delta=float(delta.sum() / max(denom.sum(), 1)),
                              ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                              mean_day_delta=float(rate.mean()),
                              sign_flip_p=float((extreme + (n > 16)) / (len(signs) + (n > 16))))
    return result


def score_sessions(model, state, tokenizer, train, evaluation, pools, condition, regime, budget, seed, args):
    """One seed and condition. Online state persists; every supervised day starts from BEST."""
    device = next(model.parameters()).device
    method = condition if regime == "supervised" else condition + "_unsup"
    directory = args.out / method / f"k{budget}" / f"s{seed}"
    selections, rows, sessions = {}, [], []
    fd.restore(model, state)
    model.configure(condition)
    online = optimizer_for(model, args.lr) if regime == "unsup" else None
    for day, (earlier, scoring) in pools.items():
        if not scoring:
            if online is not None and earlier:
                torch.manual_seed(seed + day)
                used = adapt_online(model, online, train.spikes, earlier, tokenizer, args, device)
                selections[day] = dict(status="no_scoring_trials_updated", updated_from_train_ids=used)
            else:
                selections[day] = dict(status="no_scoring_trials")
            continue
        torch.manual_seed(seed + day)
        if online is not None:
            used = adapt_online(model, online, train.spikes, earlier, tokenizer, args, device)
            observed = earlier
        else:
            used = fd.select_budget(earlier, budget, seed, day)
            if used is None:
                selections[day] = dict(status="insufficient_budget", available=len(earlier))
                continue
            fd.restore(model, state)
            model.configure(condition)
            fit_supervised(model, tokenizer, train, used, args, seed, day, device)
            observed = used
        selections[day] = dict(status="scored", updated_from_train_ids=used)
        day_rows = fd.predictions(model, tokenizer, evaluation, scoring, args.micro_batch_size,
                                  device, args.max_tokens)
        rows.extend(day_rows)
        sessions.append(dict(method=method, k=budget, seed=seed, day=day, date=train.dates[day],
                             n_observed=len(observed), n_adaptation_trials=len(used),
                             calibration_minutes=float(np.diff(train.offsets)[observed].sum() / 3000),
                             **fd.metrics(day_rows)))
    directory.mkdir(parents=True, exist_ok=True)
    fd.write_json(directory / "selections.json", selections)
    if rows:
        fd.write_rows(directory / f"{args.split}_greedy_real.csv", rows)
    return rows, sessions


def run(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.adapt_epochs, args.batch_size, args.micro_batch_size, args.max_tokens, args.n_boot) < 1:
        raise ValueError("Batch sizes, epochs, token limit and bootstrap draws must be positive")
    if (not math.isfinite(args.confidence) or args.confidence > 0 or not math.isfinite(args.lr) or args.lr <= 0
            or any(k != "all" and (not k.isdigit() or str(int(k)) != k) for k in args.budgets)
            or min(args.seeds) < 0):
        raise ValueError("Invalid confidence, learning rate, seed or budget")
    if any(len(set(v)) != len(v) for v in (args.regimes, args.conditions, args.budgets, args.seeds)):
        raise ValueError("Expected unique regimes, conditions, seeds and budgets")
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    split = checkpoint["manifest"]
    model, tokenizer = fd.load_model(args.checkpoint.parent)
    model.to(device)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Benchmark requires a fresh output directory")
    session_table, pooled, comparisons = [], [], []
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        expected = fd.manifest(train, val, heldout_dates=[split["dates"][str(i)] for i in split["future"]])
        if expected != split:
            raise ValueError("Cache does not match checkpoint chronological manifest")
        evaluation = val if args.split == "val" else fd.CacheSplit(cache, "test", allow_test=args.allow_test)
        pools = {day: fd.calibration_pool(train, evaluation, day) for day in split["future"]}
        audit = {day: dict(date=split["dates"][str(day)], earlier_train_ids=ids, scoring_ids=score)
                 for day, (ids, score) in pools.items()}
        fd.write_json(out / "run.json", dict(settings={k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, manifest=split, cohort=audit,
                                             checkpoint_epoch=checkpoint["epoch"]))
        zero_shot_runs = None
        for regime in args.regimes:
            for budget in (args.budgets if regime == "supervised" else ["0"]):
                runs = {}
                for condition in args.conditions:
                    method = condition if regime == "supervised" else condition + "_unsup"
                    by_seed = {}
                    for seed in args.seeds:
                        rows, sessions = score_sessions(model, checkpoint["model"], tokenizer, train, evaluation,
                                                        pools, condition, regime, budget, seed, args)
                        session_table.extend(sessions)
                        if rows:
                            pooled.append(dict(method=method, k=budget, seed=seed, **fd.metrics(rows)))
                            by_seed[seed] = rows
                    if by_seed:
                        runs[condition] = by_seed
                if regime == "supervised" and budget == "0" and CONDITIONS[0] in runs:
                    zero_shot_runs = runs[CONDITIONS[0]]
                if CONDITIONS[0] in runs:
                    for condition in (name for name in runs if name != CONDITIONS[0]):
                        comparisons.append(dict(regime=regime, k=budget, candidate=condition, baseline=CONDITIONS[0],
                                                **paired_stats(runs[condition], runs[CONDITIONS[0]], args.n_boot)))
                if zero_shot_runs is not None and not (regime == "supervised" and budget == "0"):
                    for condition, cand_runs in runs.items():
                        if all(len(cand_runs[s]) == len(zero_shot_runs[s]) for s in cand_runs if s in zero_shot_runs):
                            comparisons.append(dict(regime=regime, k=budget, candidate=condition, baseline="zero_shot",
                                                    **paired_stats(cand_runs, zero_shot_runs, args.n_boot)))
        if not pooled:
            raise ValueError("No scorable sessions for requested budgets")
        fd.write_rows(out / "per_session.csv", session_table)
        fd.write_rows(out / "pooled.csv", pooled)
        fd.write_json(out / "paired_comparisons.json", comparisons)
    return pooled


if __name__ == "__main__":
    run(parser().parse_args())

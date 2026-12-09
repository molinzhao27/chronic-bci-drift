#!/usr/bin/env python
"""Evaluate greedy PER and affine polar ablations on a historical CTC checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_fettuccine_recal as shared
from eval_polar_and_raw_drift import polar_factors
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import SEQUENTIAL_INPUT_ARMS, array_channel_groups, cosine_lr

NO_OPTIMIZER = ("zero_shot", "closed_form_shift_scale")
SUPERVISED_ONLY = ("seq_finetune", "prev_session_zero_shot", "closed_form_shift_scale", *SEQUENTIAL_INPUT_ARMS)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    fd.split_arguments(p)
    p.add_argument("--conditions", nargs="+", choices=ctc.CONDITIONS, default=list(ctc.CONDITIONS))
    p.add_argument("--regimes", nargs="+", choices=("supervised", "unsup_reset", "unsup_carry"),
                   default=["supervised", "unsup_reset", "unsup_carry"])
    p.add_argument("--unsup-shuffle-control", action="store_true")
    p.add_argument("--budgets", nargs="+", default=["0", "5", "10", "20", "50", "all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--adapt-epochs", type=int, default=100)
    p.add_argument("--adapt-augment", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--confidence", type=float, default=-0.5, help="Minimum mean nonblank-frame log probability")
    p.add_argument("--lr", type=float, default=8e-4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--lr-map", type=json.loads)
    group.add_argument("--tune-lr-on-past", action="store_true")
    p.add_argument("--eval-cohort", choices=("checkpoint", "fettuccine5", "tail2025", "all_future"),
                   default="checkpoint")
    p.add_argument("--selection-mode", choices=("prefix", "random"), default="prefix")
    p.add_argument("--shrinkage", type=float, default=5.)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--run-polar", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def ctc_optimizer_for(model, lr):
    """Match pretraining weight_decay=1e-5 on decoder weights; keep 0.1 identity shrinkage on pre_adapter."""
    dec_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("decoder.")]
    pre_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("decoder.")]
    groups = []
    if dec_params:
        groups.append({"params": dec_params, "lr": lr, "weight_decay": 1e-5})
    if pre_params:
        groups.append({"params": pre_params, "lr": lr, "weight_decay": 0.1})
    return torch.optim.AdamW(groups, lr=lr)


def fit_supervised(model, train, targets, ids, lr, seed, day, args):
    if not ids:
        return 0
    xs, ys = [train.spikes(i) for i in ids], targets.get(train, ids)
    optimizer = ctc_optimizer_for(model, lr)
    steps = 0
    for epoch in range(args.adapt_epochs):
        rate = cosine_lr(epoch, args.adapt_epochs, lr, 1e-5)
        for group in optimizer.param_groups:
            group["lr"] = rate
        order = np.random.default_rng([seed, day, epoch]).permutation(len(ids))
        for lo in range(0, len(ids), args.batch_size):
            batch = order[lo:lo + args.batch_size]
            _, tokens = ctc.train_batch(model, optimizer, [xs[i] for i in batch], [ys[i] for i in batch])
            steps += int(tokens > 0)
    return steps


def adapt_online(model, optimizer, read_spikes, ids, args, shuffle, seed):
    """Observe each ordered chunk before its single update. No split or transcript accessor."""
    accepted, pairs = [], []
    previous = None
    steps = 0
    for lo in range(0, len(ids), args.batch_size):
        chunk = ids[lo:lo + args.batch_size]
        xs = {i: read_spikes(i) for i in chunk}
        results = model.greedy(list(xs.values()))
        partners = dict(zip(chunk, chunk))
        if shuffle:
            # FETTUCCINE control: derange only inside the already observed chunk.
            order = np.random.default_rng([seed, lo]).permutation(chunk).tolist()
            partners = dict(zip(order, order[1:] + order[:1])) if len(order) > 1 else {order[0]: previous}
        features, labels = [], []
        for i, (pseudo, confidence) in zip(chunk, results, strict=True):
            if pseudo and confidence >= args.confidence:
                accepted.append(i)
                j = partners[i]
                if j is not None:
                    features.append(xs[j] if j in xs else read_spikes(j))
                    labels.append(pseudo)
                    pairs.append((j, i))
        if labels:
            _, tokens = ctc.train_batch(model, optimizer, features, labels)
            steps += int(tokens > 0)
        previous = chunk[-1]
    return accepted, pairs, steps


def trajectory(model, base, train, evaluation, targets, pools, condition, regime, budget, seed, lr,
               args, *, shuffle=False, target_moments=None, pilot=False):
    online = regime != "supervised"
    carry = regime == "unsup_carry" or condition in ("seq_finetune", *SEQUENTIAL_INPUT_ARMS)
    method = shared.method_name(condition, regime, shuffle)
    directory = args.out / method / f"k{budget}" / f"s{seed}"
    if not pilot:
        directory.mkdir(parents=True, exist_ok=True)
    selections, sessions, rows, polar = {}, [], [], []
    optimizer = None
    for idx, (day, (earlier, scoring)) in enumerate(sorted(pools.items())):
        torch.manual_seed(seed + day)
        if idx == 0 or not carry:
            if idx == 0 or condition in ctc.FINETUNES:
                model.decoder.load_state_dict(base["model"])
            model.configure(condition, seed)
            if online and condition not in NO_OPTIMIZER:
                optimizer = ctc_optimizer_for(model, lr)
        if not scoring:
            selections[day] = dict(status="no_scoring_trials")
            continue
        source_day = day
        if condition == "prev_session_zero_shot":
            source_day, observed = shared.previous_pool(train, evaluation, day)
        elif condition == "zero_shot":
            observed = []
        elif online:
            observed = earlier
        else:
            observed = fd.select_budget(earlier, budget, seed, day, "prefix" if pilot else args.selection_mode)
            if observed is None:
                selections[day] = dict(status="insufficient_budget", available=len(earlier))
                continue
        accepted, steps, pairs = None, 0, []
        if observed and online:
            accepted, pairs, steps = adapt_online(model, optimizer, train.spikes, observed, args, shuffle, seed + day)
        elif observed and condition == "closed_form_shift_scale":
            model.pre_adapter.match_moments(fd.channel_moments(train, observed), target_moments,
                                            len(observed), args.shrinkage)
        elif observed:
            steps = fit_supervised(model, train, targets, observed, lr, seed, source_day, args)
        selections[day] = dict(status="scored", calibration_day=source_day, observed_train_ids=observed,
                               accepted_train_ids=accepted, neural_and_pseudo_ids=pairs)
        day_rows = ctc.hypotheses(model, evaluation, scoring, args.batch_size, targets.tokenizer)
        sessions.append(dict(method=method, regime=regime, k=budget, seed=seed, day=day, date=train.dates[day],
                             calibration_day=source_day, n_observed=len(observed),
                             n_accepted=len(accepted) if accepted is not None else None, optimizer_steps=steps,
                             calibration_minutes=float(np.diff(train.offsets)[observed].sum() / 3000),
                             trainable_parameters=model.trainable_count()))
        rows.extend(day_rows)
        if condition == "affine" and not pilot:
            path = directory / f"day{day}.pt"
            fd.save_checkpoint(path, dict(day=day, seed=seed, budget=budget, method=method, split=args.split,
                                          base_epoch=base["epoch"], base_sha256=args.base_sha256,
                                          train_index_sha256=base["manifest"]["train_index_sha256"],
                                          scoring_ids=scoring, delta_weight=model.pre_adapter.delta_weight.detach().cpu(),
                                          bias=model.pre_adapter.bias.detach().cpu()))
            if args.run_polar:
                geometry, hyps = ctc.polar_hypotheses(model, evaluation, scoring, args.batch_size,
                                                      targets.tokenizer, polar_factors)
                polar.append(dict(file=str(path), method=method, seed=seed, k=budget, day=day, split=args.split,
                                  trial_ids=scoring, geometry=geometry, scores=hyps))
    # Freeze every day's hypotheses first, including polar variants, before reading any scoring label.
    rows = targets.score(evaluation, rows)
    for session in sessions:
        session.update(ctc.metrics([r for r in rows if r["day"] == session["day"]]))
    for item in polar:
        item["rows"] = {k: targets.score(evaluation, v) for k, v in item.pop("scores").items()}
        item["scores"] = {k: ctc.metrics(v) for k, v in item["rows"].items()}
    if not pilot:
        fd.write_json(directory / "selections.json", selections)
        if rows:
            fd.write_rows(directory / f"{args.split}_greedy_real.csv", rows)
    return rows, sessions, polar


def tune_rates(model, base, train, val, targets, args):
    past = base["manifest"]["past"]
    pools = {d: fd.calibration_pool(train, val, d) for d in past}
    days = [d for d in past[1:] if len(pools[d][0]) >= 5][-3:]
    if not days:
        raise ValueError("Past LR tuning needs a historical validation day with five earlier trials")
    selected, scores = {}, {}
    for condition in args.conditions:
        if condition in NO_OPTIMIZER:
            continue
        if condition == "prev_session_zero_shot" and "full_finetune" in selected:
            selected[condition] = selected["full_finetune"]
            scores[condition] = scores["full_finetune"]
            print(f"[tune] cond={condition} reused_lr={selected[condition]}", flush=True)
            continue
        grid = []
        for lr in shared.LR_GRID:
            try:
                rows, _, _ = trajectory(model, base, train, val, targets, {d: pools[d] for d in days},
                                        condition, "supervised", "5", args.seeds[0], lr, args, pilot=True)
                per = ctc.metrics(rows)["per"]
                if not math.isfinite(per):
                    per = None
            except RuntimeError as exc:
                if "non-finite" not in str(exc):
                    raise
                per = None
            grid.append(dict(lr=lr, per=per))
        finite = [entry for entry in grid if entry["per"] is not None]
        if not finite:
            raise RuntimeError(f"All LR_GRID candidates diverged for condition={condition}")
        selected[condition] = min(finite, key=lambda entry: entry["per"])["lr"]
        scores[condition] = grid
        print(f"[tune] cond={condition} selected_lr={selected[condition]}", flush=True)
    return dict(days=days, scores=scores, selected=selected)


def paired_per(candidate, baseline, n_boot):
    return shared.paired_stats(candidate, baseline, n_boot, measures=(("per", ctc.phoneme_errors),))


def polar_comparisons(items, cohorts, common, n_boot):
    """Pool paired polar ablations over exactly the runs whose affine maps produced them."""
    groups = {}
    for item in items:
        group = groups.setdefault((item["method"], item["k"]), {})
        for component, rows in item.pop("rows").items():
            group.setdefault(component, {}).setdefault(item["seed"], []).extend(rows)
    pairs = (("affine", "zero_shot"), ("polar_u", "affine"), ("polar_p", "affine"),
             ("polar_u", "polar_p"), ("block_so", "polar_u"), ("polar_u", "zero_shot"),
             ("polar_p", "zero_shot"), ("block_so", "zero_shot"))
    for (method, budget), group in groups.items():
        for cohort, days in cohorts.items():
            for candidate, baseline in pairs:
                labels = dict(regime="polar", affine_method=method, cohort=cohort, k=budget,
                              candidate=candidate, baseline=baseline)
                yield from shared.pair_on_scored_days(group[candidate], group[baseline], days, common,
                                                      n_boot, paired_per, labels)


def validate(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if args.run_polar and ("affine" not in args.conditions or args.split != "val"):
        raise ValueError("--run-polar requires affine and validation scoring")
    if min(args.batch_size, args.n_boot, args.adapt_epochs) < 1 or min(args.seeds) < 0:
        raise ValueError("Invalid epochs, batch size, bootstrap draws or seed")
    if not 0 < args.lr < math.inf or not 0 <= args.shrinkage < math.inf or not -math.inf < args.confidence <= 0:
        raise ValueError("Invalid LR, shrinkage or log probability threshold")
    if any(k != "all" and (not k.isdigit() or str(int(k)) != k) for k in args.budgets):
        raise ValueError("Expected nonnegative integer budgets or all")
    if any(len(set(v)) != len(v) for v in (args.conditions, args.regimes, args.budgets, args.seeds)):
        raise ValueError("Duplicate condition, regime, budget or seed")
    rates = args.lr_map
    if rates is not None and (not isinstance(rates, dict) or set(rates) - set(ctc.CONDITIONS) or
                              any(type(v) not in (float, int) or not 0 < v < math.inf for v in rates.values())):
        raise ValueError("Invalid --lr-map")


def run(args):
    validate(args)
    base, args.base_sha256 = fd.load_checkpoint(args.checkpoint)
    info, split = base["run"], base["manifest"]
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Benchmark requires a fresh output directory")
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    targets = ctc.PhonemeTargets()
    if info["vocab"] != targets.tokenizer.to_dict():
        raise ValueError("Checkpoint phoneme vocabulary differs from BIT")
    model = ctc.CTCRecal(info["backbone"], info["dataset"], adapt_augment=args.adapt_augment).to(args.device)
    session_table, pooled, comparisons, polar = [], [], [], []
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        if (train.dataset, train.in_channels) != (info["dataset"], info["in_channels"]):
            raise ValueError("Cache dataset or channel count differs from checkpoint")
        fd.verify_manifest(train, val, split)
        if args.device == "cuda":
            train.preload()
            val.preload()
        pilot = dict(days=[], scores={}, selected=args.lr_map or {})
        if args.tune_lr_on_past:
            pilot = tune_rates(model, base, train, val, targets, args)
        fd.write_json(args.out / "past_lr.json", pilot)
        evaluation = val if args.split == "val" else fd.CacheSplit(cache, "test", allow_test=args.allow_test)
        if evaluation is not val and args.device == "cuda":
            evaluation.preload()
        target = None
        if "closed_form_shift_scale" in args.conditions and "supervised" in args.regimes:
            target = fd.channel_moments(train, train.indices(split["past"]))
        days = fd.cohort_days(split, args.eval_cohort)
        pools = {d: fd.calibration_pool(train, evaluation, d) for d in days}
        cohorts = {args.eval_cohort: set(days)}
        if args.eval_cohort == "all_future":
            cohorts.update({key: set(fd.cohort_days(split, key)) for key in ("fettuccine5", "tail2025")})
        required = max((int(k) for k in args.budgets if k != "all"), default=0) if "supervised" in args.regimes else 0
        common = {d for d, (ids, scoring) in pools.items() if scoring and len(ids) >= required}
        fd.write_json(args.out / "run.json", dict(
            settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            backbone=info["backbone"], provenance=info["provenance"], dataset=train.dataset,
            in_channels=train.in_channels, manifest=split, common_budget_days=sorted(common),
            array_channel_groups=array_channel_groups(train.in_channels).tolist(), lr_map=pilot["selected"],
            cohort={d: dict(earlier_train_ids=ids, scoring_ids=score) for d, (ids, score) in pools.items()}))
        online_runs = {}
        reusable = {}
        for regime in args.regimes:
            online = regime != "supervised"
            for budget in (["0"] if online else args.budgets):
                runs = {}
                for condition in args.conditions:
                    if online and condition in SUPERVISED_ONLY:
                        continue
                    control = online and args.unsup_shuffle_control and condition != "zero_shot"
                    for shuffle in ((False, True) if control else (False,)):
                        key = condition + ("_shuffled_control" if shuffle else "")
                        method = shared.method_name(condition, regime, shuffle)
                        by_seed = {}
                        for seed in args.seeds:
                            cache_key = None
                            if condition == "prev_session_zero_shot" and not online:
                                cache_key = ("prev_session_zero_shot", seed)
                            elif condition == "zero_shot":
                                cache_key = ("zero_shot",)
                            if cache_key is not None and cache_key in reusable:
                                src_dir, c_rows, c_sessions = reusable[cache_key]
                                directory = args.out / method / f"k{budget}" / f"s{seed}"
                                directory.mkdir(parents=True, exist_ok=True)
                                (directory / "selections.json").write_text((src_dir / "selections.json").read_text())
                                if c_rows:
                                    fd.write_rows(directory / f"{args.split}_greedy_real.csv", c_rows)
                                rows = [dict(r) for r in c_rows]
                                sessions = [dict(s, method=method, k=budget, seed=seed) for s in c_sessions]
                                factors = []
                            else:
                                rows, sessions, factors = trajectory(
                                    model, base, train, evaluation, targets, pools, condition, regime, budget, seed,
                                    pilot["selected"].get(condition, args.lr), args, shuffle=shuffle, target_moments=target)
                                if cache_key is not None:
                                    src_dir = args.out / method / f"k{budget}" / f"s{seed}"
                                    reusable[cache_key] = (src_dir, [dict(r) for r in rows], [dict(s) for s in sessions])
                            if rows:
                                by_seed[seed] = rows
                            session_table.extend(sessions)
                            polar.extend(factors)
                        if by_seed:
                            runs[key] = by_seed
                            per = np.mean([ctc.metrics(r)["per"] for r in by_seed.values()])
                            print(f"[eval] done regime={regime} k={budget} cond={key} mean_per={per:.4f}", flush=True)
                shared.report_runs(runs, cohorts, common, regime, budget, args, pooled, comparisons,
                                   metrics=ctc.metrics, stats=paired_per, full_finetune="full_finetune")
                if online:
                    online_runs[regime] = runs
        if "unsup_carry" in online_runs and "unsup_reset" in online_runs:
            carry, reset = online_runs["unsup_carry"], online_runs["unsup_reset"]
            for arm in sorted((carry.keys() & reset.keys()) - {"zero_shot"}):
                for cohort, cohort_set in cohorts.items():
                    comparisons.extend(shared.pair_on_scored_days(
                        carry[arm], reset[arm], cohort_set, common, args.n_boot, paired_per,
                        dict(regime="carry_vs_reset", arm=arm, cohort=cohort, k="0",
                             candidate="unsup_carry", baseline="unsup_reset")))
    comparisons.extend(polar_comparisons(polar, cohorts, common, args.n_boot))
    if not pooled:
        raise ValueError("No scorable sessions")
    # Pooled minutes sum each actually observed session once for this seed and cohort.
    by_method = {}
    for row in session_table:
        by_method.setdefault((row["method"], row["k"], row["seed"]), []).append(row)
    for row in pooled:
        sessions = by_method[row["method"], row["k"], row["seed"]]
        minutes = [s["calibration_minutes"] for s in sessions if s["day"] in cohorts[row["cohort"]]]
        row.update(calibration_minutes=sum(minutes), mean_session_calibration_minutes=float(np.mean(minutes)),
                   trainable_parameters=sessions[0]["trainable_parameters"])
    for table in (session_table, pooled, comparisons, polar):
        for row in table:
            row.update(backbone=info["backbone"], dataset=train.dataset, init_scope=info["provenance"]["scope"])
    fd.write_rows(args.out / "per_session.csv", session_table)
    fd.write_rows(args.out / "pooled.csv", pooled)
    fd.write_json(args.out / "paired_comparisons.json", comparisons)
    if args.run_polar:
        fd.write_json(args.out / "polar_per.json", polar)
    return pooled


if __name__ == "__main__":
    run(parser().parse_args())

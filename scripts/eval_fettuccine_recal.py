#!/usr/bin/env python
"""Compare input recalibrators and FETTUCCINE finetuning on a checkpoint's held-out sessions."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import CONDITIONS, INPUT_ARMS, LATENT_ARMS, SEQUENTIAL_INPUT_ARMS, cosine_lr
from bit_experiments.textmetrics import char_errors, word_errors


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--checkpoint", type=Path, required=True, help="BEST.pt beside the saved backbone/")
    p.add_argument("--out", type=Path, required=True)
    fd.split_arguments(p)
    p.add_argument("--save-android-adapters-dir", type=Path, default=argparse.SUPPRESS,
                   help="Save validation-only daily input/latent states under METHOD/kK/sSEED/dayN.pt")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--regimes", nargs="+", choices=("supervised", "unsup_reset", "unsup_carry", "unsup"),
                   default=["supervised", "unsup_reset", "unsup_carry"])
    p.add_argument("--budgets", nargs="+", default=["0", "5", "10", "20", "50", "all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--adapt-epochs", type=int, default=100, help="Fixed supervised epochs, Appendix K")
    p.add_argument("--lr", type=float, default=8e-4)
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--lr-map", type=json.loads, help='JSON object, e.g. {"shift_scale":0.003}')
    opt.add_argument("--tune-lr-on-past", action="store_true",
                     help="Choose per-arm LR by pooled historical validation WER on the last three eligible past days")
    p.add_argument("--selection-mode", choices=("prefix", "random"), default="prefix")
    p.add_argument("--eval-cohort", choices=("checkpoint", "fettuccine5", "tail2025", "all_future"),
                   default="checkpoint")
    p.add_argument("--adapt-augment", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--shrinkage", type=float, default=5., help="Closed-form moment prior in trials")
    p.add_argument("--unsup-shuffle-control", action="store_true",
                   help="Also run a causal control with mismatched neural trials and accepted pseudo-labels")
    p.add_argument("--batch-size", type=int, default=16, help="Supervised effective batch or online chunk size")
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--confidence", type=float, default=-1., help="Minimum mean lexical-token log probability (nats)")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--n-boot", type=int, default=10_000, help="Paired session-cluster bootstrap draws")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def optimizer_for(model, lr):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.1)


def fit_supervised(model, tokenizer, train, ids, args, seed, day, device, on_epoch=None):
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
        if on_epoch and epoch + 1 in (5, 10, 20, 40, 60, 80, 100):
            on_epoch(epoch + 1)


@dataclass
class OnlineUpdate:
    accepted: dict[int, list[int]]
    training_pairs: list[tuple[int, int]]


def adapt_online(model, optimizer, read_spikes, ids, tokenizer, args, device):
    """One causal pass, in block/trial order. This interface cannot access a reference."""
    accepted, training_pairs = {}, []
    previous = None
    for start in range(0, len(ids), args.batch_size):
        chunk = ids[start:start + args.batch_size]
        xs = [read_spikes(i) for i in chunk]
        features, pseudo = [], []
        partners = dict(zip(chunk, chunk))
        if getattr(args, "shuffle", False):
            # Derange within the observed chunk. A singleton can borrow only from the past.
            order = np.random.default_rng([args.shuffle_seed, start]).permutation(chunk).tolist()
            partners = dict(zip(order, order[1:] + order[:1])) if len(order) > 1 else {order[0]: previous}
        for lo in range(0, len(xs), args.micro_batch_size):
            batch = xs[lo:lo + args.micro_batch_size]
            with fd.autocast(device):
                results = model.greedy([x.to(device) for x in batch], tokenizer.prefix_tokens, args.max_tokens)
            for i, result in zip(chunk[lo:lo + len(batch)], results, strict=True):
                if result.complete and result.tokens and result.mean_logprob >= args.confidence:
                    accepted[i] = result.tokens
                    partner = partners[i]
                    if partner is not None:
                        features.append(read_spikes(partner) if partner == previous else xs[chunk.index(partner)])
                        pseudo.append(result.tokens + [tokenizer.eos_token_id])
                        training_pairs.append((partner, i))
        if pseudo:
            fd.train_batch(model, optimizer, features, pseudo, tokenizer.prefix_tokens, args.micro_batch_size, device)
        previous = chunk[-1]
    return OnlineUpdate(accepted, training_pairs)


def paired_stats(candidate, baseline, n_boot, measures=(("wer", word_errors), ("cer", char_errors))):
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
        totals = defaultdict(lambda: np.zeros((len(measures), 2)))
        for key in keys:
            for j, (_, measure) in enumerate(measures):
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
    result = dict(day_ids=sorted(totals), sign_flip_patterns=len(signs), exact_sign_flip=n <= 16, days=n, trials=len(keys), seeds=len(counts), bootstrap_draws=n_boot)
    for j, (metric, _) in enumerate(measures):
        delta, denom = sessions[:, j].T
        rate = delta / np.maximum(denom, 1)
        bootstrap = delta[draws].sum(1) / np.maximum(denom[draws].sum(1), 1)
        extreme = (np.abs(signs @ rate) >= abs(rate.sum()) - 1e-12).sum()
        result[metric] = dict(pooled_delta=float(delta.sum() / max(denom.sum(), 1)),
                              ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                              mean_day_delta=float(rate.mean()),
                              sign_flip_p=float((extreme + (n > 16)) / (len(signs) + (n > 16))))
    return result


def previous_pool(train, evaluation, day):
    prev = max((d for d in train.dates if d < day), default=None)
    if prev is None:
        raise ValueError(f"Day {day} has no preceding session")
    earlier, scored = fd.calibration_pool(train, evaluation, prev)
    # With no scoring block on the previous day, all of its train blocks are earlier.
    return prev, earlier if scored else sorted(train.indices([prev]), key=lambda i: (train.blocks[i], train.trials[i]))


def method_name(condition, regime, shuffle=False):
    if regime == "supervised":
        return condition
    return f"{condition}_{regime}" + ("_shuffled" if shuffle else "")


def save_android_adapter(path, model, *, day, split, val_index_sha256, checkpoint_sha256):
    """Save only the fitted daily maps. Finetuning changes the backbone and needs a full export."""
    if split != "val" or type(day) is not int or day < 0:
        raise ValueError("Android daily adapters require a validation day and --val-only")
    if model.condition not in (*INPUT_ARMS, *LATENT_ARMS):
        raise ValueError("Expected a daily input or latent adapter")
    for digest in (val_index_sha256, checkpoint_sha256):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Missing Android validation or checkpoint SHA-256")

    def state(module):
        return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Daily adapter already exists at {path}")
    fd.save_checkpoint(path, dict(
        split=split, val_index_sha256=val_index_sha256, checkpoint_sha256=checkpoint_sha256,
        day_id=day, condition=model.condition, pre_adapter=state(model.pre_adapter),
        latent_adapter=state(model.latent_adapter)))


def score_sessions(model, state, tokenizer, train, evaluation, pools, condition, regime, budget, seed, args,
                   *, target_moments=None, curves=None, shuffle=False):
    device = next(model.parameters()).device
    args = copy(args)
    args.shuffle = shuffle
    online = regime in ("unsup", "unsup_carry", "unsup_reset")
    method = method_name(condition, regime, shuffle)
    directory = args.out / method / f"k{budget}" / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    selections, rows, sessions, diagnostics = {}, [], [], []
    carry = regime in ("unsup", "unsup_carry") or condition in ("fettuccine_seq_finetune", *SEQUENTIAL_INPUT_ARMS)
    optimizer = None
    for index, day in enumerate(sorted(pools)):
        earlier, scoring = pools[day]
        torch.manual_seed(seed + day)
        if index == 0 or not carry:
            fd.restore(model, state)
            model.configure(condition, getattr(args, "adapt_augment", "auto"), shuffle_seed=seed)
            if online and condition != "zero_shot":
                optimizer = optimizer_for(model, args.lr)
        if not scoring:
            selections[day] = dict(status="no_scoring_trials")
            continue
        source_day = day
        if condition == "prev_session_zero_shot":
            source_day, observed = previous_pool(train, evaluation, day)
        elif condition == "zero_shot":
            observed = []
        elif online:
            observed = earlier
        else:
            observed = fd.select_budget(earlier, budget, seed, day, args.selection_mode)
            if observed is None:
                selections[day] = dict(status="insufficient_budget", available=len(earlier))
                continue
        used = observed
        accepted = None
        selection = dict(status="scored", calibration_day=source_day, observed_train_ids=observed)
        if online and condition != "zero_shot":
            args.shuffle_seed = seed + day
            update = adapt_online(model, optimizer, train.spikes, observed, tokenizer, args, device)
            accepted = len(update.accepted)
            used = [feature for feature, _ in update.training_pairs]
            selection.update(accepted_train_ids=list(update.accepted), neural_and_pseudo_ids=update.training_pairs)
            diagnostics.append((len(sessions), update.accepted))
        elif condition == "closed_form_shift_scale" and observed:
            model.pre_adapter.match_moments(fd.channel_moments(train, observed), target_moments,
                                            len(observed), args.shrinkage)
        elif observed:
            def record_curve(epoch):
                result = fd.predictions(model, tokenizer, evaluation, scoring, args.micro_batch_size,
                                        device, args.max_tokens)
                curves.append(dict(day=day, k=budget, seed=seed, epoch=epoch, **fd.metrics(result)))
            oracle = condition == "fettuccine_finetune" and args.split == "val" and curves is not None
            fit_supervised(model, tokenizer, train, observed, args, seed, source_day, device,
                           record_curve if oracle else None)
        if condition == "affine" and not getattr(args, "lr_pilot", False):
            fd.save_checkpoint(directory / f"day{day}.pt", dict(
                day=day, seed=seed, budget=budget, method=method, split=args.split,
                base_epoch=args.checkpoint_epoch, train_index_sha256=train.signature(),
                base_sha256=args.base_sha256, scoring_ids=scoring,
                delta_weight=model.pre_adapter.delta_weight.detach().cpu(), bias=model.pre_adapter.bias.detach().cpu()))
        if getattr(args, "save_android_adapters_dir", None) is not None and not getattr(args, "lr_pilot", False):
            if condition in (*INPUT_ARMS, *LATENT_ARMS):
                adapter = args.save_android_adapters_dir / method / f"k{budget}" / f"s{seed}" / f"day{day}.pt"
                save_android_adapter(adapter, model, day=int(day), split=args.split,
                                     val_index_sha256=args.android_val_index_sha256,
                                     checkpoint_sha256=args.base_sha256)
        selections[day] = selection | dict(updated_from_train_ids=used)
        day_rows = fd.predictions(model, tokenizer, evaluation, scoring, args.micro_batch_size, device, args.max_tokens)
        rows.extend(day_rows)
        sessions.append(dict(method=method, k=budget, seed=seed, day=day, date=train.dates[day],
                             calibration_day=source_day, n_observed=len(observed), n_accepted=accepted,
                             n_adaptation_trials=len(used), pseudo_label_wer=None,
                             calibration_minutes=float(np.diff(train.offsets)[observed].sum() / 3000),
                             trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             **fd.metrics(day_rows)))
    # Only now, after the final optimizer update in this trajectory, read diagnostic labels.
    for index, hypotheses in diagnostics:
        if hypotheses:
            sessions[index]["pseudo_label_wer"] = fd.wer([train.reference(i) for i in hypotheses],
                                                         [tokenizer.decode(ids) for ids in hypotheses.values()])
    fd.write_json(directory / "selections.json", selections)
    if rows:
        fd.write_rows(directory / f"{args.split}_greedy_real.csv", rows)
    return rows, sessions


LR_GRID = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
NO_OPTIMIZER = ("zero_shot", "closed_form_shift_scale")
SUPERVISED_ONLY = ("closed_form_shift_scale", "prev_session_zero_shot", "fettuccine_seq_finetune", *SEQUENTIAL_INPUT_ARMS)


def tune_rates(model, state, tokenizer, train, val, past, args):
    """Supervised LR pilot, five prefix trials per historical day, same seed across candidates."""
    pools = {d: fd.calibration_pool(train, val, d) for d in past}
    days = [d for d in sorted(past) if len(pools[d][0]) >= 5 and d > min(past)][-3:]
    if not days:
        raise ValueError("LR tuning needs a past validation day with five earlier trials")
    grid, rates = {}, {}
    for condition in args.conditions:
        if condition in NO_OPTIMIZER:
            continue
        if condition == "prev_session_zero_shot" and "fettuccine_finetune" in rates:
            rates[condition] = rates["fettuccine_finetune"]
            grid[condition] = grid["fettuccine_finetune"]
            print(f"[tune] cond={condition} reused_lr={rates[condition]}", flush=True)
            continue
        grid[condition] = []
        for lr in LR_GRID:
            pilot = copy(args)
            pilot.lr, pilot.split, pilot.selection_mode, pilot.lr_pilot = lr, "val", "prefix", True
            pilot.out = args.out / "past_lr_pilot" / str(lr)
            rows, _ = score_sessions(model, state, tokenizer, train, val, {d: pools[d] for d in days},
                                     condition, "supervised", "5", args.seeds[0], pilot)
            grid[condition].append(dict(lr=lr, wer=fd.metrics(rows)["wer"]))
        rates[condition] = min(grid[condition], key=lambda r: r["wer"])["lr"]
        print(f"[tune] cond={condition} selected_lr={rates[condition]}", flush=True)
    fd.write_json(args.out / "past_lr.json", dict(days=days, scores=grid, selected=rates))
    return rates


def contrast_pairs(runs, full_finetune="fettuccine_finetune"):
    sequential_baseline = "seq_finetune" if full_finetune == "full_finetune" else "fettuccine_seq_finetune"
    explicit = {
        ("ortho4x128_seq", "ortho4x128"),
        ("shift_scale_ortho4x128_seq", "shift_scale_ortho4x128"),
        ("shift_scale_ortho4x128_seq", sequential_baseline),
        ("ortho4x128", "ortho4x128_shuffled"),
        ("shift_scale_ortho4x128", "shift_scale_ortho4x128_shuffled"),
        ("block_affine4x128", "affine"),
        ("so512", "ortho4x128"),
        ("shift_scale_so512", "shift_scale_ortho4x128"),
    }
    pairs = []
    for candidate, baseline in itertools.combinations(runs, 2):
        if (baseline, candidate) in explicit:
            candidate, baseline = baseline, candidate
        anchor = "shift_scale_ortho4x128"
        if ((baseline == anchor and candidate != "shift_scale_ortho4x128_seq")
                or candidate in ("zero_shot", full_finetune) and baseline != "zero_shot"):
            candidate, baseline = baseline, candidate
        if (candidate == anchor or baseline in ("zero_shot", full_finetune)
                or (candidate, baseline) in explicit
                or candidate.removesuffix("_shuffled_control") == baseline.removesuffix("_shuffled_control")):
            pairs.append((candidate, baseline))
    return pairs


def report_runs(runs, cohorts, common, regime, budget, args, pooled, comparisons, *,
                metrics=fd.metrics, stats=paired_stats, full_finetune="fettuccine_finetune"):
    for cohort, days in cohorts.items():
        for key, by_seed in runs.items():
            name = method_name(key.removesuffix("_shuffled_control"), regime, key.endswith("_shuffled_control"))
            for seed, rows in by_seed.items():
                available = [r for r in rows if r["day"] in days]
                if available:
                    pooled.append(dict(cohort=cohort, method=name, k=budget, seed=seed,
                                       days=len({r["day"] for r in available}), **metrics(available)))
        for candidate, baseline in contrast_pairs(runs, full_finetune):
            comparisons.extend(pair_on_scored_days(
                runs[candidate], runs[baseline], days, common, args.n_boot, stats,
                dict(regime=regime, cohort=cohort, k=budget, candidate=candidate, baseline=baseline)))


def pair_on_scored_days(candidate, baseline, days, common, n_boot, stats, labels):
    """Pair exactly the scored sessions across seeds, separately for each budget-day scope."""
    arms = (candidate, baseline)
    shared = days.intersection(*({r["day"] for r in rows} for arm in arms for rows in arm.values()))
    for scope, allowed in (("common_budgets", common & shared), ("available", shared)):
        if allowed:
            paired = [{s: [r for r in rows if r["day"] in allowed] for s, rows in arm.items()} for arm in arms]
            yield dict(**labels, day_scope=scope, **stats(*paired, n_boot))


def run(args):
    android = getattr(args, "save_android_adapters_dir", None)
    if android is not None:
        if args.split != "val" or args.allow_test:
            raise ValueError("--save-android-adapters-dir requires --val-only and --split val")
        if android.resolve() == args.out.resolve():
            raise ValueError("Use a separate directory to preserve the original affine checkpoints")
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.adapt_epochs, args.batch_size, args.micro_batch_size, args.max_tokens, args.n_boot) < 1:
        raise ValueError("Batch sizes, epochs, token limit and bootstrap draws must be positive")
    if (not math.isfinite(args.confidence) or args.confidence > 0 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.shrinkage) or args.shrinkage < 0
            or any(k != "all" and (not k.isdigit() or str(int(k)) != k) for k in args.budgets)
            or min(args.seeds) < 0):
        raise ValueError("Invalid confidence, learning rate, shrinkage, seed or budget")
    args.regimes = ["unsup_carry" if r == "unsup" else r for r in args.regimes]
    if any(len(set(v)) != len(v) for v in (args.regimes, args.conditions, args.budgets, args.seeds)):
        raise ValueError("Expected unique regimes, conditions, seeds and budgets")
    rates = {} if args.lr_map is None else args.lr_map
    if (not isinstance(rates, dict) or set(rates) - set(CONDITIONS)
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in rates.values())):
        raise ValueError("--lr-map requires known conditions and positive numeric rates")
    checkpoint, args.base_sha256 = fd.load_checkpoint(args.checkpoint)
    split = checkpoint["manifest"]
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    model, tokenizer = fd.load_model(args.checkpoint.parent)
    model.to(args.device)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Benchmark requires a fresh output directory")
    args.checkpoint_epoch = checkpoint["epoch"]
    session_table, pooled, comparisons, curves = [], [], [], []
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        if (model.dataset, model.in_channels) != (train.dataset, train.in_channels):
            raise ValueError("Cache dataset or channel count differs from checkpoint")
        fd.verify_manifest(train, val, split)
        if args.device == "cuda":
            train.preload()
            val.preload()
        if args.tune_lr_on_past:
            rates = tune_rates(model, checkpoint["model"], tokenizer, train, val, split["past"], args)
            print(f"[eval] tuned past LR map: {json.dumps(rates)}", flush=True)
        target = None
        if "closed_form_shift_scale" in args.conditions and "supervised" in args.regimes:
            target = fd.channel_moments(train, train.indices(split["past"]))
        evaluation = val if args.split == "val" else fd.CacheSplit(cache, "test", allow_test=args.allow_test)
        if args.device == "cuda" and evaluation is not val:
            evaluation.preload()
        days = fd.cohort_days(split, args.eval_cohort)
        pools = {d: fd.calibration_pool(train, evaluation, d) for d in days}
        cohorts = {args.eval_cohort: set(days)}
        if args.eval_cohort == "all_future":
            cohorts.update({c: set(fd.cohort_days(split, c)) for c in ("fettuccine5", "tail2025")})
        required = max((int(k) for k in args.budgets if k != "all"), default=0) if "supervised" in args.regimes else 0
        common = {d for d, (ids, score) in pools.items() if score and len(ids) >= required}
        audit = {d: dict(date=train.dates[d], earlier_train_ids=ids, available=len(ids), scoring_ids=score,
                         common_budget_day=d in common) for d, (ids, score) in pools.items()}
        fd.write_json(out / "run.json", dict(settings={k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, manifest=split,
                                             dataset=train.dataset, in_channels=train.in_channels,
                                             array_blocks=train.in_channels // 128, cohort=audit,
                                             common_budget_days=sorted(common), lr_map=rates))
        reusable = {}
        for regime in args.regimes:
            online = regime != "supervised"
            for budget in (["0"] if online else args.budgets):
                runs = {}
                for condition in args.conditions:
                    if online and condition in SUPERVISED_ONLY:
                        continue
                    opts = copy(args)
                    if android is not None:
                        opts.android_val_index_sha256 = split["val_index_sha256"]
                    opts.lr = rates.get(condition, args.lr)
                    control = online and condition != "zero_shot" and args.unsup_shuffle_control
                    for shuffle in ((False, True) if control else (False,)):
                        key = condition + ("_shuffled_control" if shuffle else "")
                        method = method_name(condition, regime, shuffle)
                        by_seed = {}
                        for seed in args.seeds:
                            cache_key = None
                            if condition == "prev_session_zero_shot" and not online:
                                cache_key = ("prev_session_zero_shot", seed)
                            elif condition == "zero_shot" or (not online and budget == "0" and condition != "affine"):
                                cache_key = ("zero_shot_eval",)
                            if android is not None and condition not in ("zero_shot", "prev_session_zero_shot"):
                                # A reused zero-shot score has no fitted state to save.
                                cache_key = None
                            if cache_key is not None and cache_key in reusable:
                                src_dir, c_rows, c_sessions = reusable[cache_key]
                                directory = args.out / method / f"k{budget}" / f"s{seed}"
                                directory.mkdir(parents=True, exist_ok=True)
                                (directory / "selections.json").write_text((src_dir / "selections.json").read_text())
                                if c_rows:
                                    fd.write_rows(directory / f"{args.split}_greedy_real.csv", c_rows)
                                rows = [dict(r) for r in c_rows]
                                sessions = [dict(s, method=method, k=budget, seed=seed) for s in c_sessions]
                            else:
                                rows, sessions = score_sessions(model, checkpoint["model"], tokenizer, train, evaluation,
                                                                pools, condition, regime, budget, seed, opts,
                                                                target_moments=target, curves=curves, shuffle=shuffle)
                                if cache_key is not None:
                                    src_dir = args.out / method / f"k{budget}" / f"s{seed}"
                                    reusable[cache_key] = (src_dir, [dict(r) for r in rows], [dict(s) for s in sessions])
                            session_table.extend(sessions)
                            if rows:
                                by_seed[seed] = rows
                        if by_seed:
                            runs[key] = by_seed
                            mean_wer = float(np.mean([fd.metrics(r)["wer"] for r in by_seed.values()]))
                            print(f"[eval] done regime={regime} k={budget} cond={key} mean_wer={mean_wer:.4f}", flush=True)
                report_runs(runs, cohorts, common, regime, budget, args, pooled, comparisons)
        if not pooled:
            raise ValueError("No scorable sessions for requested regimes and budgets")
        fd.write_rows(out / "per_session.csv", session_table)
        fd.write_rows(out / "pooled.csv", pooled)
        fd.write_json(out / "paired_comparisons.json", comparisons)
        best = {}
        for row in curves:
            key = row["day"], row["k"], row["seed"]
            if key not in best or row["wer"] < best[key]["wer"]:
                best[key] = row
        fd.write_json(out / "finetune_curves.json", dict(role="validation oracle bound", primary="fixed final epoch",
                                                        epochs=curves, oracle_best=list(best.values())))
    return pooled


if __name__ == "__main__":
    run(parser().parse_args())

#!/usr/bin/env python
"""Freeze Wave 7's chronological T15 calibration split using only /train metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments.textmetrics import normalize  # noqa: E402

DEFAULT_OUT = ROOT / "results/paper1/wave7_block_split_manifest.json"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def partition_cal(ids, days, prompts):
    """Allocate 20% confirmation quotas by day, keeping repeated prompts together."""
    groups = defaultdict(list)
    counts = Counter(days[i] for i in ids)
    for i in ids:
        groups[prompts[i]].append(i)
    if len(groups) < 2:
        raise ValueError("Need at least two distinct held-out prompts")

    # Largest remainders within each era avoid accumulating per-day rounding error.
    remaining = {day: n // 5 for day, n in counts.items()}
    for late in (False, True):
        era = [d for d in counts if (39 <= d <= 44) == late]
        extras = round(sum(counts[d] for d in era) / 5) - sum(remaining[d] for d in era)
        for d in sorted(era, key=lambda d: (-(counts[d] % 5), d))[:extras]:
            remaining[d] += 1

    # Assign multi-row groups before filling remaining slots with singletons.
    # A fixed hash breaks ties independently of input order and training seeds.
    ordered = sorted(groups, key=lambda p: (-len(groups[p]), fingerprint(p)))
    confirm = set()
    for prompt in ordered:
        rows = groups[prompt]
        need = Counter(days[i] for i in rows)
        if all(remaining[d] >= n for d, n in need.items()):
            confirm.update(rows)
            for d, n in need.items():
                remaining[d] -= n
    if not confirm:  # Tiny fixtures or a cohort made entirely of large repeats.
        confirm.update(groups[ordered[-1]])
    return [i for i in ids if i not in confirm], sorted(confirm)


def build_manifest(train):
    if train.group.name != "/train" or train.dataset != "brandman_2024_text" or train.in_channels != 512:
        raise ValueError("Wave 7 requires T15 /train")
    days = train.days.tolist()
    blocks = train.blocks.tolist()  # Native block_num is stored as 'block' in this cache.
    prompts = [normalize(s) for s in train.group["sentence"].asstr()[:]]
    by_day = defaultdict(set)
    for day, block in zip(days, blocks, strict=True):
        by_day[day].add(block)
    last = {d: max(bs) for d, bs in by_day.items() if len(bs) >= 2}
    inner = [i for i, d in enumerate(days) if blocks[i] != last.get(d)]
    held = [i for i, d in enumerate(days) if blocks[i] == last.get(d)]
    seen = {prompts[i] for i in inner}
    cal = [i for i in held if prompts[i] not in seen]
    dropped = [i for i in held if prompts[i] in seen]
    select, confirm = partition_cal(cal, days, prompts)
    splits = dict(inner_train=inner, cal_select=select, cal_confirm=confirm, dropped=dropped)

    def counts(day_set):
        result = {}
        for name, ids in {**splits, "cal": cal}.items():
            subset = [i for i in ids if days[i] in day_set]
            result[name] = len(subset)
            result[name + "_words"] = sum(len(prompts[i].split()) for i in subset)
        return result

    manifest = dict(
        format="wave7_block_split_v1",
        train_index_sha256=train.signature(),
        normalized_prompts_sha256=fingerprint(prompts),
        train_ids_sha256=fingerprint(inner),
        heldout_blocks={str(d): last[d] for d in sorted(last)},
        **{name + "_ids": ids for name, ids in splits.items()},
        counts=counts(by_day),
        per_day_counts={str(d): counts({d}) for d in sorted(by_day)},
        late_day_counts=counts(range(39, 45)),
    )
    manifest["split_sha256"] = fingerprint(manifest)
    return manifest


def load_manifest(path, train):
    """Rebuild against the current cache so even a re-hashed overlapping split fails."""
    frozen = json.loads(Path(path).read_text())
    expected = build_manifest(train)
    if fingerprint(frozen) != fingerprint(expected):
        raise ValueError("Wave 7 block split manifest differs from the deterministic /train split")
    return expected


def training_manifest(train, frozen):
    """Use the /train calendar and bind checkpoints to the exact internal selection."""
    split = fd.manifest(train, train, all_days=True)
    split.update(
        val_index_sha256=None,
        holdout_cal_split=True,
        block_split_sha256=frozen["split_sha256"],
        train_ids_sha256=frozen["train_ids_sha256"],
        selection_split="cal_select",
        n_inner_train=len(frozen["inner_train_ids"]),
        n_cal_select=len(frozen["cal_select_ids"]),
        n_cal_confirm=len(frozen["cal_confirm_ids"]),
    )
    return split


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--val-only", action="store_true", help="Compatibility flag. Only /train is accessed.")
    args = parser.parse_args(argv)
    with h5py.File(args.cache, "r") as cache:
        train = fd.CacheSplit(cache, "train")
        if args.out.exists():
            frozen = load_manifest(args.out, train)
        else:
            frozen = build_manifest(train)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fd.write_json(args.out, frozen)
    print(json.dumps({k: frozen[k] for k in ("counts", "late_day_counts", "train_index_sha256", "split_sha256")}))
    return frozen


if __name__ == "__main__":
    main()

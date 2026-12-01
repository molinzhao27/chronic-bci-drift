#!/usr/bin/env python
"""Summarize validation recalibration cost, calibration vocabulary and fitted affine geometry offline."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import mean, median

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import array_channel_groups
from bit_experiments.paper2_facts import method_fields, parameter_counts
from bit_experiments.textmetrics import aligned_indices, normalize
from eval_polar_and_raw_drift import polar_factors


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def vocabulary_split(predictions, vocabulary):
    """Assign insertions to the preceding reference word, or the first for leading insertions."""
    counts = Counter()
    for row in predictions:
        ref, hyp = (normalize(row[field]).split() for field in ("ref", "hyp"))
        previous = 0
        for i, j in aligned_indices(ref, hyp):
            if not ref:
                counts["unanchored_insertions"] += 1
                continue
            group = "seen" if ref[previous if i is None else i] in vocabulary else "unseen"
            if i is None:
                counts[group + "_insertions"] += 1
            else:
                previous = i
                counts[group + "_words"] += 1
                counts[group + "_reference_errors"] += j is None or ref[i] != hyp[j]
    result = dict(unanchored_insertions=counts["unanchored_insertions"])
    for group in ("seen", "unseen"):
        words, errors, insertions = (counts[group + suffix] for suffix in ("_words", "_reference_errors", "_insertions"))
        result.update({group + "_words": words, group + "_reference_errors": errors,
                       group + "_insertions": insertions,
                       group + "_in_cal_wer": (errors + insertions) / words if words else None})
    return result


def vocabulary_rows(directory, sessions, train, val):
    predictions = defaultdict(list)
    for row in read_rows(directory / "val_greedy_real.csv"):
        predictions[int(row["day"])].append(row)
    selections = json.loads((directory / "selections.json").read_text())
    result = []
    for session in sessions:
        day, k = int(session["day"]), session["k"]
        selection = selections[str(day)]
        source = int(selection["calibration_day"])
        ids = selection["observed_train_ids"]
        if (selection["status"] != "scored" or source != int(session["calibration_day"]) or
                len(set(ids)) != len(ids) or any(i < 0 or i >= len(train.days) or train.days[i] != source for i in ids)):
            raise ValueError(f"Inconsistent calibration selection in {directory}, day {day}")
        rows = predictions.pop(day)
        if sorted(int(r["trial_id"]) for r in rows) != val.indices([day]):
            raise ValueError(f"Validation trial IDs differ from cache in {directory}, day {day}")
        # Online k0 trajectories can observe neural trials, but have no labeled calibration words.
        vocabulary = {word for i in ids for word in normalize(train.reference(i)).split()} if k != "0" else set()
        result.append(dict(method=session["method"], k=k, seed=int(session["seed"]), day=day,
                           calibration_day=source, vocabulary_size=len(vocabulary), trials=len(rows),
                           **vocabulary_split(rows, vocabulary)))
    if predictions:
        raise ValueError(f"Unexpected validation days in {directory}")
    return result


@cache
def legacy_whisper_count(method, channels, size, checkpoint):
    """Older Whisper session tables omitted the parameter count."""
    arm = method_fields(method)["arm"]
    if arm in ("lora_only", "prev_session_zero_shot", "fettuccine_finetune", "fettuccine_seq_finetune"):
        summary = Path(checkpoint).parent / "summary.json" if checkpoint else None
        if size is None and summary and summary.is_file():
            params = json.loads(summary.read_text())["parameters"]
            return params["lora"] + (0 if arm == "lora_only" else params["adapter"])
        if size is None:
            raise ValueError(f"Supply --whisper-size for legacy {arm} rows without the training summary")
    subject = {256: "t12", 512: "t15"}[channels]
    # All other arm counts depend only on channel count.
    return cached_parameter_counts()[f"{subject}_{size or 'base'}"]["trainable"][arm]


cached_parameter_counts = cache(parameter_counts)


def calibration_curve(sessions, val, run, whisper_size):
    by_arm = defaultdict(list)
    for row in sessions:
        by_arm[row["method"], row["k"]].append(row)

    @cache
    def reference_lengths(day):
        ids = val.indices([day])
        refs = [normalize(val.reference(i)) for i in ids]
        return len(ids), sum(len(s.split()) for s in refs), sum(map(len, refs))

    curve = []
    for (method, k), group in by_arm.items():
        minutes = [float(r["calibration_minutes"]) for r in group]
        if len({(r["seed"], r["day"]) for r in group}) != len(group):
            raise ValueError(f"Duplicate session for {method}, k={k}")
        parameters = {int(r["trainable_parameters"]) if r.get("trainable_parameters") else
                      legacy_whisper_count(method, val.in_channels, whisper_size, run["settings"].get("checkpoint"))
                      for r in group}
        if len(parameters) != 1:
            raise ValueError(f"Inconsistent parameter counts for {method}, k={k}")
        result = dict(method=method, k=k, days=len({r["day"] for r in group}), sessions=len(group),
                      trials=sum(int(r["trials"]) for r in group), trainable_parameters=parameters.pop(),
                      mean_calibration_minutes=mean(minutes), median_calibration_minutes=median(minutes))
        if "per" in group[0]:
            edits = sum(int(r["edits"]) for r in group)
            phones = sum(int(r["phonemes"]) for r in group)
            result.update(phoneme_edits=edits, phonemes=phones, pooled_per=edits / max(phones, 1))
        else:
            # Legacy per_session.csv has full-precision rates. Recover exact counts using the
            # validation references scored on that day, even for exports without trial CSVs.
            totals = Counter()
            for row in group:
                trials, words, chars = reference_lengths(int(row["day"]))
                if int(row["trials"]) != trials:
                    raise ValueError(f"Validation trial count differs from cache on day {row['day']}")
                for metric, length in (("wer", words), ("cer", chars)):
                    edits = float(row[metric]) * max(length, 1)
                    if abs(edits - round(edits)) > 1e-6:
                        raise ValueError(f"Cannot recover integer {metric} edits for {row}")
                    totals[metric] += round(edits)
                    totals[metric + "_denom"] += length
            result.update(word_edits=totals["wer"], words=totals["wer_denom"],
                          character_edits=totals["cer"], characters=totals["cer_denom"],
                          pooled_wer=totals["wer"] / max(1, totals["wer_denom"]),
                          pooled_cer=totals["cer"] / max(1, totals["cer_denom"]))
        curve.append(result)
    return curve


def polar_heatmap(paths, channels, train_sha, base_sha):
    groups = array_channel_groups(channels).numpy()
    identity = np.eye(channels)
    # Rows are outputs and columns are inputs. Native channels are all TX, then all SBP.
    half = channels // 2
    array_id = np.empty(channels, dtype=int)
    for i, group in enumerate(groups):
        array_id[group] = i
    within = array_id[:, None] == array_id
    day_sums = defaultdict(lambda: np.zeros_like(identity))
    day_counts = Counter()
    pooled_energy = Counter()
    samples = []
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        day = int(state["day"]) if "day" in state else int(path.stem.removeprefix("day"))
        if (state.get("split", "val") != "val" or state.get("train_index_sha256", train_sha) != train_sha or
                (base_sha and state.get("base_sha256", base_sha) != base_sha)):
            raise ValueError(f"Affine provenance mismatch in {path}")
        weight = state["weight"] if "weight" in state else state["delta_weight"]
        if tuple(weight.shape) != identity.shape:
            raise ValueError(f"Wrong affine shape in {path}")
        matrix = weight.double().numpy()
        if "weight" not in state:
            matrix = identity + matrix
        factors, geometry = polar_factors(matrix)
        delta = factors["orthogonal"] - identity
        day_sums[day] += np.abs(delta)
        day_counts[day] += 1
        sq = np.square(delta)
        energy = dict(within_array=sq[within].sum(), cross_array=sq[~within].sum(),
                      tx_to_tx=sq[:half, :half].sum(), sbp_to_sbp=sq[half:, half:].sum(),
                      tx_sbp_cross=sq[:half, half:].sum() + sq[half:, :half].sum())
        total = energy["within_array"] + energy["cross_array"]
        samples.append(dict(file=str(path), day=day, seed=state.get("seed"), k=state.get("budget"),
                            method=state.get("method"), rank=geometry["rank"], squared_frobenius=total,
                            **{k: v / total if total else None for k, v in energy.items()}))
        pooled_energy.update(energy)
    heat = sum(values / day_counts[day] for day, values in day_sums.items()) / len(day_sums)
    total = pooled_energy["within_array"] + pooled_energy["cross_array"]
    blocks = [dict(output_array=i, input_array=j, mean_abs_delta_u=float(heat[np.ix_(a, b)].mean()))
              for i, a in enumerate(groups) for j, b in enumerate(groups)]
    return heat, dict(days=len(day_sums), maps=len(paths), samples=samples, array_blocks=blocks,
                      heatmap_aggregation="Mean absolute entry across fits within day, then across days.",
                      energy_aggregation="Sum of squared entries across fitted maps divided by total squared Frobenius norm.",
                      squared_frobenius=total, energy_fractions={k: v / total if total else None
                                                                 for k, v in pooled_energy.items()},
                      full_heatmap="mean_abs_delta_u.npy")


def run(args):
    directory = args.recal_dir
    run_info = json.loads((directory / "run.json").read_text())
    if run_info["settings"]["split"] != "val":
        raise ValueError("Mechanism analysis requires validation recalibration output")
    sessions = read_rows(directory / "per_session.csv")
    if not sessions:
        raise ValueError("No scored sessions")
    trajectories = defaultdict(list)
    for row in sessions:
        trajectories[row["method"], row["k"], row["seed"]].append(row)
    vocab, missing = [], []
    paths = args.affine or sorted(directory.glob("affine/k50/s*/day*.pt"))
    with h5py.File(args.cache, "r") as h5:
        train, val = fd.CacheSplit(h5, "train"), fd.CacheSplit(h5, "val")
        fd.verify_manifest(train, val, run_info["manifest"])
        if (train.dataset, train.in_channels) != (run_info["dataset"], run_info["in_channels"]):
            raise ValueError("Run and cache participant or channel count differ")
        curve = calibration_curve(sessions, val, run_info, args.whisper_size)
        if "per" not in sessions[0]:
            for (method, k, seed), rows in trajectories.items():
                folder = directory / method / f"k{k}" / f"s{seed}"
                if (folder / "selections.json").is_file() and (folder / "val_greedy_real.csv").is_file():
                    vocab.extend(vocabulary_rows(folder, rows, train, val))
                else:
                    missing.append(dict(method=method, k=k, seed=int(seed)))
        polar = None
        if paths:
            if len(set(p.resolve() for p in paths)) != len(paths):
                raise ValueError("Duplicate affine files")
            heat, polar = polar_heatmap(paths, train.in_channels, train.signature(),
                                        run_info["settings"].get("base_sha256"))
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(dataset=train.dataset, split="val", recal_dir=str(directory), cache=str(args.cache),
                  calibration_aggregation="One calibration time per scored day and seed. Errors and reference "
                                          "lengths summed across those sessions.",
                  calibration_curve=curve,
                  vocabulary_splits=vocab, missing_vocabulary_inputs=missing,
                  vocabulary_policy="k=0 has no labeled vocabulary. Insertions use the preceding reference word "
                                    "or the first for leading insertions. Empty references have unanchored insertions.",
                  polar_heatmap=polar)
    fd.write_rows(args.out / "calibration_curve.csv", curve)
    if vocab:
        fd.write_rows(args.out / "vocabulary_splits.csv", vocab)
    if polar:
        np.save(args.out / polar["full_heatmap"], heat)
        fd.write_rows(args.out / "polar_array_blocks.csv", polar["array_blocks"])
        fd.write_rows(args.out / "polar_energy.csv", polar["samples"])
    fd.write_json(args.out / "mechanisms.json", result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("--recal-dir", "--cache", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--affine", type=Path, nargs="+", help="Defaults to affine/k50/s*/day*.pt")
    p.add_argument("--whisper-size", choices=("base", "small"),
                   help="Size for older Whisper exports missing both trainable counts and the training summary")
    p.add_argument("--val-only", action="store_true", help="Only validation runs are supported")
    return p


if __name__ == "__main__":
    run(parser().parse_args())

"""Summarize the offline Paper 2 evaluators' published files without loading weights."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr

from .mechinterp_part1 import partial_r

ROOT = Path(__file__).resolve().parents[2]
RAW = Path("mechinterp/phase2/raw_drift_check")
GEOMETRY = ("covariance_fro", "covariance_log_euclidean", "pca_angle_l2_rad")
CHANNELS = {"t15": 512, "t12": 256}
RUNS = ("t15_base", "t12_base", "t15_small")
FILES = ("pooled.csv", "per_session.csv", "paired_comparisons.json", "past_lr.json", "polar_wer.json")
CONTRASTS = {
    ("ortho4x128_seq", "ortho4x128"),
    ("shift_scale_ortho4x128_seq", "shift_scale_ortho4x128"),
    ("shift_scale_ortho4x128_seq", "fettuccine_seq_finetune"),
    ("ortho4x128", "ortho4x128_shuffled"),
    ("shift_scale_ortho4x128", "shift_scale_ortho4x128_shuffled"),
    ("shift_scale_ortho4x128", "fettuccine_finetune"),
    ("shift_scale_ortho4x128", "zero_shot"),
    ("so512", "ortho4x128"),
    ("block_affine4x128", "affine"),
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_name(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def raw_facts(results, subject):
    path = results / RAW / f"raw_{subject}.json"
    data = load_json(path)
    if data["subject"] != subject or data["split"] != "train":
        raise ValueError(f"Unexpected raw drift provenance in {path}")
    sessions = {s["day"]: s for s in data["sessions"]}
    pairs = data["pairs"]
    groups = {"all_pairs": pairs}
    out = {k: data[k] for k in ("response", "inference", "resampling", "top_k", "covariance_ridge",
                                "cache_preprocessing", "split")}
    out.update(source=source_name(path), sessions=len(sessions), fits=data["fits"],
               partial_spearman_control="1/n_a + 1/n_b, n = session frames")
    if subject == "t15":
        dates = sorted(date.fromisoformat(s["date"]) for s in sessions.values())
        gap, start, end = max(((b - a).days, a, b) for a, b in zip(dates, dates[1:]))
        out["hiatus"] = dict(start=start.isoformat(), end=end.isoformat(), days=gap)
        after = {day for day, s in sessions.items() if s["date"] >= end.isoformat()}
        groups["excluding_hiatus"] = [p for p in pairs if (p["day_a"] in after) == (p["day_b"] in after)]

    for scope, rows in groups.items():
        lag = [p["lag_days"] for p in rows]
        nuisance = [1 / sessions[p["day_a"]]["frames"] + 1 / sessions[p["day_b"]]["frames"] for p in rows]
        for metric, fits in out["fits"].items():
            fit = fits[scope]
            if len(rows) != fit["n_pairs"]:
                raise ValueError(f"Pair count mismatch in {path}: {metric}/{scope}")
            # Spearman ranks (average ties) are computed anew inside the retained pair set.
            r = spearmanr(list(zip(lag, [p[metric] for p in rows], nuisance))).statistic
            fit["partial_spearman"] = float(partial_r(r[0, 1], r[0, 2], r[1, 2]))
    return out


def w2_facts(results):
    path = results / RAW / "w2_t15_hiatus.json"
    rows = load_json(path)
    for row in rows:
        for scope in ("all_pairs", "excluding_hiatus"):
            lo, hi = row[scope]["ci95"]
            row[scope]["ci_includes_zero"] = lo <= 0 <= hi
    return dict(source=source_name(path), response="squared geodesic distance", ranks=rows)


def parameter_counts():
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    from bit_experiments.fettuccine_whisper import CONDITIONS, FettuccineWhisper, array_channel_groups

    specs = load_json(ROOT / "configs/paper2_whisper_shapes.json")
    counts = {}
    # Meta tensors retain parameter shapes, shared storage identities and requires_grad flags.
    with torch.device("meta"):
        for subject, channels in CHANNELS.items():
            for size, spec in specs.items():
                backbone = WhisperForConditionalGeneration(WhisperConfig(**spec["config"]))
                whisper_total = sum(p.numel() for p in backbone.parameters())
                model = FettuccineWhisper(backbone, in_channels=channels)
                total = sum(p.numel() for p in model.parameters())
                arms = {}
                for arm in CONDITIONS:
                    model.configure(arm)
                    arms[arm] = sum(p.numel() for p in model.parameters() if p.requires_grad)
                counts[f"{subject}_{size}"] = dict(
                    in_channels=channels, array_shape=list(array_channel_groups(channels).shape),
                    config_source=spec["source"],
                    count_source="FettuccineWhisper.configure / InputRecalibration, unique requires_grad parameters",
                    whisper_backbone_total=whisper_total,
                    fettuccine_total_before_recalibration=total, trainable=arms,
                    fraction_of_fettuccine_finetune={a: n / arms["fettuccine_finetune"] for a, n in arms.items()},
                    full_so_to_array_so_ratio=arms["so512"] / arms["ortho4x128"],
                )
    return counts


def method_fields(method):
    # The evaluator encodes online pseudo-label shuffle after the regime.
    # A shuffled array wiring has its own condition name before the regime.
    match = re.fullmatch(r"(.+)_(unsup_carry|unsup_reset)(_shuffled)?", method)
    if match:
        arm, regime, shuffle = match.groups()
        return dict(arm=arm, regime=regime, shuffled_control=bool(shuffle))
    return dict(arm=method, regime="supervised", shuffled_control=False)


def csv_records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = []
        for row in csv.DictReader(stream):
            for key in ("seed", "day", "days", "trials", "calibration_day", "n_observed", "n_accepted",
                        "n_adaptation_trials"):
                if key in row:
                    row[key] = int(row[key]) if row[key] else None
            for key in ("wer", "cer", "calibration_minutes", "pseudo_label_wer"):
                if key in row:
                    row[key] = float(row[key]) if row[key] else None
            rows.append(row | method_fields(row["method"]))
    return rows


def daily_minutes(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["method"], row["k"])
        day = grouped[key][row["day"]]
        if row["seed"] in day:
            raise ValueError(f"Repeated session row: {key}, day {row['day']}, seed {row['seed']}")
        day[row["seed"]] = row["calibration_minutes"]
    # Average seeds within day first. Each physical session then has equal weight.
    return [dict(method=method, k=k, **method_fields(method), days=len(days),
                 mean_daily_calibration_minutes=mean(mean(v.values()) for v in days.values()))
            for (method, k), days in sorted(grouped.items())]


def key_contrasts(comparisons):
    selected = []
    for source in comparisons:
        a, b = source["candidate"], source["baseline"]
        paired_shuffle = source["regime"] != "supervised" and (
            a == b + "_shuffled_control" or b == a + "_shuffled_control")
        if (a, b) not in CONTRASTS and (b, a) not in CONTRASTS and not paired_shuffle:
            continue
        reverse = (b, a) in CONTRASTS or (paired_shuffle and a.endswith("_shuffled_control"))
        row = dict(source)
        if reverse:
            row.update(candidate=b, baseline=a, source_candidate=a, source_baseline=b)
            for metric in ("wer", "cer"):
                v = source[metric]
                row[metric] = dict(v, pooled_delta=-v["pooled_delta"], mean_day_delta=-v["mean_day_delta"],
                                   ci95=[-v["ci95"][1], -v["ci95"][0]])
        selected.append(row)
    return selected


def polar_facts(rows, channels):
    samples, groups = [], defaultdict(list)
    for row in rows:
        if row["in_channels"] != channels or row["split"] != "val":
            raise ValueError("Polar data do not match participant width and validation split")
        geometry, scores = row["geometry"], row["scores"]
        blocks = row["array_blocks"]
        chance = geometry["chance_block_diagonal_fraction"]
        if blocks * 128 != channels or not math.isclose(chance, 1 / blocks):
            raise ValueError("Polar chance fraction differs from physical array layout")
        file = Path(row["file"])
        # Standard saved affine weights are <method>/k<budget>/s<seed>/day<day>.pt.
        match = re.search(r"(?:^|/)([^/]+)/k(all|\d+)/s(\d+)/[^/]+$", str(file))
        key = match.groups() if match else (None, None, None)
        sample = dict(file=str(file), day=row["day"], method=key[0], k=key[1],
                      seed=int(key[2]) if key[2] is not None else None,
                      scores={name: scores[src] for name, src in (
                          ("zero_shot", "zero_shot"), ("affine", "affine"), ("polar_u", "orthogonal"),
                          ("polar_p", "symmetric"), ("block_so", "block_so"))},
                      det_u=geometry["det_u"], chance_block_diagonal_fraction=chance,
                      reported_delta_block_diagonal_energy_fraction=geometry["delta_block_diagonal_energy_fraction"],
                      # At identity the producer's fraction is 1 by convention, but 0/0 has no energy share.
                      delta_block_diagonal_energy_fraction=(None if geometry.get("delta_u_fro") == 0
                                                            else geometry["delta_block_diagonal_energy_fraction"]))
        samples.append(sample)
        groups[key].append(sample)

    summaries = []
    for (method, k, seed), group in groups.items():
        energy = [r["delta_block_diagonal_energy_fraction"] for r in group
                  if r["delta_block_diagonal_energy_fraction"] is not None]
        summaries.append(dict(method=method, k=k, seed=int(seed) if seed is not None else None,
                              matrices=len(group), det_u_counts=dict(Counter(str(r["det_u"]) for r in group)),
                              mean_delta_block_diagonal_energy_fraction=mean(energy) if energy else None,
                              defined_energy_fractions=len(energy),
                              chance_block_diagonal_fraction=group[0]["chance_block_diagonal_fraction"],
                              mean_per_matrix_scores={arm: {m: mean(s["scores"][arm][m] for s in group)
                                                             for m in ("wer", "cer")} for arm in group[0]["scores"]}))
    return dict(
        source_score_keys={"polar_u": "orthogonal", "polar_p": "symmetric"},
        aggregation="Arithmetic mean across supplied affine matrices within method, budget and seed. "
                    "Zero-energy matrices have an undefined U-I energy fraction and are omitted from that mean.",
        samples=samples, groups=summaries,
    )


def ingest_run(directory, subject):
    paths = {f: directory / f for f in FILES}
    present = {f for f, p in paths.items() if p.is_file()}
    run = load_json(directory / "run.json") if (directory / "run.json").is_file() else {}
    tuned_lr = bool(run.get("settings", {}).get("tune_lr_on_past", True))
    req = set(FILES) - (set() if tuned_lr else {"past_lr.json"})
    files_map = {
        f: ("available" if f in present else ("not_applicable" if f == "past_lr.json" and not tuned_lr and present else "pending"))
        for f in FILES
    }
    status = "pending" if not present else ("available" if req <= present else "partial")
    result = dict(directory=source_name(directory), files=files_map, status=status)
    if run:
        if run.get("settings", {}).get("split", "val") != "val" or run.get("in_channels", CHANNELS[subject]) != CHANNELS[subject]:
            raise ValueError(f"Unexpected split or participant in {directory}/run.json")
    if "pooled.csv" in present:
        result["pooled"] = csv_records(paths["pooled.csv"])
    if "per_session.csv" in present:
        result["per_session"] = csv_records(paths["per_session.csv"])
        result["calibration_minutes"] = daily_minutes(result["per_session"])
    if "paired_comparisons.json" in present:
        result["key_contrasts"] = key_contrasts(load_json(paths["paired_comparisons.json"]))
    if "past_lr.json" in present:
        result["past_lr"] = load_json(paths["past_lr.json"])
    if "polar_wer.json" in present:
        result["polar"] = polar_facts(load_json(paths["polar_wer.json"]), CHANNELS[subject])
    return result


def summarize(results, directories):
    return dict(
        schema_version=1,
        raw_drift={s: raw_facts(results, s) for s in CHANNELS},
        w2_t15=w2_facts(results),
        parameter_counts=parameter_counts(),
        recalibration={key: ingest_run(directories[key], key.split("_")[0]) for key in RUNS},
        rate_units="WER, CER, paired deltas and their CIs are fractions. A paired delta is candidate minus baseline.",
        calibration_minutes_unit="Mean across evaluated days, averaging seeds within day, per method and budget. "
                                 "Time is observed neural recording duration. Online k=0 refers to the label budget.",
    )

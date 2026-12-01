#!/usr/bin/env python
"""Decoder-free train-cache drift, T15 W2 hiatus sensitivity, and validation-only affine polar ablations."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import h5py
import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments.drift_statistics import UndefinedSlope, pair_statistics

HIATUS = (date(2024, 7, 28).toordinal(), date(2025, 1, 10).toordinal())
DATASETS = {"t15": "brandman_2024_text", "t12": "willett_2023_text"}


def write_json(path, result):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def lag_edges(dates, subject):
    cuts = (1, 10, 20, 35, 55, 80) if subject == "t12" else (1, 15, 45, 100, 200, 360)
    span = int(np.ptp(dates))
    return [cut for cut in cuts if cut <= span] + [span + 1]


def hiatus_strata(dates):
    dates = np.asarray(dates)
    if np.any((dates > HIATUS[0]) & (dates < HIATUS[1])) or not (dates.min() <= HIATUS[0] < HIATUS[1] <= dates.max()):
        raise ValueError("T15 dates must straddle the July 28 to January 10 recording hiatus")
    return dates >= HIATUS[1]


def fits(dates, distances, edges, *, t15, resampling, allow_undefined=False):
    groups = {"all_pairs": None}
    if t15:
        groups["excluding_hiatus"] = hiatus_strata(dates)
    result = {}
    for name, strata in groups.items():
        try:
            stats = pair_statistics(dates, distances, edges, strata=strata, **resampling)
        except UndefinedSlope as exc:
            if not allow_undefined:
                raise
            i, j = np.triu_indices(len(dates), 1)
            count = len(i) if strata is None else int(np.count_nonzero(strata[i] == strata[j]))
            result[name] = dict(beta=None, ci95=None, permutation_p=None, n_pairs=count, reason=str(exc))
            continue
        result[name] = dict(beta=stats["beta_geo"], ci95=stats["beta_geo_ci95"],
                            permutation_p=stats["p_greater"], n_pairs=stats["n_pairs"],
                            bins=[dict(lo=b["lo"], hi=b["hi"], n_pairs=b["n_pairs"], mean_days=b["mean_days"],
                                       mean_response=b["mean_geo_msd"]) for b in stats["bins"]],
                            bootstrap_valid=stats["valid_bootstrap_replicates"])
    return result


def session_features(group, offsets, ids, top_k, ridge):
    """Merge centered scatter matrices over contiguous frame chunks, in float64."""
    channels = group["spikes"].shape[1]
    if not 1 <= top_k < channels or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected 1 <= top-k < channels and positive finite covariance ridge")
    n, mean, scatter = 0, np.zeros(channels), np.zeros((channels, channels))
    for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
        end = offsets[run[-1] + 1]
        for start in range(offsets[run[0]], end, 4096):
            x = group["spikes"][start:min(start + 4096, end)].astype(np.float64)
            batch_mean = x.mean(0)
            x -= batch_mean
            delta = batch_mean - mean
            merged = n + len(x)
            scatter += x.T @ x + np.outer(delta, delta) * (n * len(x) / merged)
            mean += delta * (len(x) / merged)
            n = merged
    if n < 2:
        raise ValueError("A session needs at least two neural frames")
    cov = scatter / (n - 1)
    eigenvalues, eig = linalg.eigh(cov)
    log_cov = (eig * np.log(eigenvalues.clip(0) + ridge)) @ eig.T
    std = cov.diagonal().clip(0) ** 0.5
    return dict(n_frames=n, mean=mean, std=std, log_std=.5 * np.log(std**2 + ridge),
                covariance=cov, log_covariance=log_cov, pcs=eig[:, -top_k:])


def raw_drift(path, subject, top_k, ridge, resampling):
    with h5py.File(path, "r") as cache:
        if cache.attrs.get("dataset") != DATASETS[subject]:
            raise ValueError(f"Unexpected {subject} cache")
        preprocessing = json.loads(cache.attrs.get("meta_json", "null"))
        group = cache["train"]
        offsets, day_ids = group["offsets"][:], group["day_idx"][:]
        raw_dates = group["day"].asstr()[:]
        if (len(offsets) != len(day_ids) + 1 or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                or offsets[-1] != len(group["spikes"])):
            raise ValueError("Invalid train-cache frame offsets")
        sessions, features, dates = [], [], []
        for day in np.unique(day_ids):
            ids = np.flatnonzero(day_ids == day)
            day_dates = {date(*map(int, json.loads(s))) for s in set(raw_dates[ids])}
            if len(day_dates) != 1:
                raise ValueError("Multiple dates for one session")
            recorded = day_dates.pop()
            dates.append(recorded.toordinal())
            f = session_features(group, offsets, ids, top_k, ridge)
            features.append(f)
            sessions.append(dict(day=int(day), date=recorded.isoformat(), trials=len(ids), frames=f["n_frames"]))
    dates = np.asarray(dates)
    i, j = np.triu_indices(len(dates), 1)
    pairs = []
    metric_names = {"mean": "mean_l2", "std": "std_l2", "log_std": "log_gain_l2",
                    "covariance": "covariance_fro", "log_covariance": "covariance_log_euclidean"}
    for a, b in zip(i, j):
        left, right = features[a], features[b]
        angles = linalg.subspace_angles(left["pcs"], right["pcs"])
        metrics = {name: float(linalg.norm(left[key] - right[key])) for key, name in metric_names.items()}
        pairs.append(dict(day_a=sessions[a]["day"], day_b=sessions[b]["day"], lag_days=int(dates[b] - dates[a]),
                          pca_angle_l2_rad=float(linalg.norm(angles)), **metrics))
    slopes = {}
    for key in (*metric_names.values(), "pca_angle_l2_rad"):
        distances = np.array([p[key] for p in pairs])
        slopes[key] = fits(dates, distances, lag_edges(dates, subject), t15=subject == "t15",
                           resampling=resampling, allow_undefined=True)
    return dict(subject=subject, split="train", cache=str(path), cache_preprocessing=preprocessing,
                top_k=top_k, covariance_ridge=ridge,
                response="distance (unsquared), equally weighted occupied log-lag bins",
                inference="moving-block session bootstrap; one-sided date permutation within retained eras",
                resampling=resampling, sessions=sessions, pairs=pairs, fits=slopes)


def refit_w2(path, resampling):
    data = json.loads(path.read_text())
    dates = np.array([date.fromisoformat(row["date"]).toordinal() for row in data["sessions"]])
    if data["dataset"] != "t15":
        raise ValueError("Expected T15 W2 results")
    if "pair_squared_geodesics" not in data:
        raise ValueError(f"{path} contains only aggregate lag bins. Supply pair-level W2 JSON or use --rebuild-w2.")
    edges = [b["lo"] for b in data["bins"]] + [data["bins"][-1]["hi"]]
    result = fits(dates, np.asarray(data["pair_squared_geodesics"]), edges, t15=True, resampling=resampling)
    if not np.isclose(result["all_pairs"]["beta"], data["beta_geo"], rtol=1e-10, atol=1e-12):
        raise ValueError("Pairwise W2 distances do not reproduce the original slope")
    return dict(source=str(path), rank=data["rank"], archived_beta=data["beta_geo"],
                archived_ci95=data["beta_geo_ci95"], resampling=resampling, **result)


def polar_factors(matrix):
    from bit_experiments.fettuccine_whisper import array_channel_groups

    a = np.asarray(matrix, dtype=np.float64)
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or not a.shape[0] or a.shape[0] % 128
            or not np.isfinite(a).all()):
        raise ValueError("Expected a finite square affine weight with 128 channels per physical array")
    channels = a.shape[0]
    n_blocks = channels // 128
    u, p = linalg.polar(a, side="right")
    det_u = float(np.linalg.slogdet(u)[0])
    eigenvalues = linalg.eigvalsh(p)
    rank = int((eigenvalues > np.finfo(float).eps * channels * eigenvalues[-1]).sum())
    blocks = np.zeros_like(u)
    cross = u.copy()
    delta_u = u - np.eye(channels)
    delta_cross = delta_u.copy()
    for indices in array_channel_groups(channels).numpy():
        ix = np.ix_(indices, indices)
        left, _, right = linalg.svd(u[ix])
        left[:, -1] *= np.linalg.slogdet(left @ right)[0]
        blocks[ix] = left @ right
        cross[ix] = 0
        delta_cross[ix] = 0
    energy = float(np.square(cross).sum())
    fraction = energy / float(np.square(u).sum())
    delta_total = float(np.square(delta_u).sum())
    delta_cross_energy = float(np.square(delta_cross).sum())
    delta_cross_frac = delta_cross_energy / delta_total if delta_total > 0 else 0.0
    return dict(affine=a, orthogonal=u, symmetric=p, block_so=blocks), dict(
        rank=rank, positive_definite=rank == channels, det_u=det_u,
        cross_array_energy=energy,
        cross_array_energy_fraction=fraction, block_diagonal_energy_fraction=1. - fraction,
        delta_u_fro=float(math.sqrt(delta_total)),
        delta_cross_array_energy_fraction=delta_cross_frac,
        delta_block_diagonal_energy_fraction=1. - delta_cross_frac,
        chance_block_diagonal_fraction=1. / n_blocks,
        reconstruction_fro=float(linalg.norm(u @ p - a)),
        orthogonality_fro=float(linalg.norm(u.T @ u - np.eye(channels))))


polar_components = polar_factors  # Existing analysis entry point.


def score_polar(args):
    import torch
    from bit_experiments import fettuccine_data as fd

    if not args.checkpoint or not args.affine:
        raise ValueError("Polar WER requires --checkpoint and --affine")
    base, base_sha = fd.load_checkpoint(args.checkpoint)
    model, tokenizer = fd.load_model(args.checkpoint.parent)
    fd.restore(model, base["model"])
    model.to(args.device)
    results = []
    cache_paths = {DATASETS["t12"]: args.t12_cache, DATASETS["t15"]: args.t15_cache}
    channels = model.in_channels
    identity = np.eye(channels)
    with h5py.File(cache_paths[model.dataset], "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        if (model.dataset, channels) != (train.dataset, train.in_channels):
            raise ValueError("Cache dataset or channel count differs from checkpoint")
        fd.verify_manifest(train, val, base["manifest"])
        for path in args.affine:
            state = torch.load(path, map_location="cpu", weights_only=True)
            day = state.get("day", args.affine_day)
            if day not in train.dates or day <= max(base["manifest"]["past"]):
                raise ValueError("Affine scoring requires a future session ID (use --affine-day for bare weights)")
            if (state.get("split", "val") != "val" or state.get("base_sha256", base_sha) != base_sha
                    or state.get("train_index_sha256", train.signature()) != train.signature()):
                raise ValueError("Affine artifact has a mismatched split, cache, or base checkpoint")
            ids = val.indices([day])
            if not ids or state.get("scoring_ids", ids) != ids:
                raise ValueError("Affine validation trial IDs differ from cache")
            key = "weight" if "weight" in state else "delta_weight"
            weight = state[key]
            if weight.shape != (channels, channels):
                raise ValueError(f"Expected a {channels} by {channels} affine {key}")
            a = weight if key == "weight" else torch.from_numpy(identity) + weight
            transforms, geometry = polar_components(a)
            bias = state["bias"]
            if bias.shape != (channels,) or not torch.isfinite(bias).all():
                raise ValueError("Invalid affine bias")
            scores = {}
            for name in ("zero_shot", *transforms):
                model.configure("zero_shot" if name == "zero_shot" else "affine")
                if name != "zero_shot":
                    with torch.no_grad():
                        model.pre_adapter.delta_weight.copy_(torch.from_numpy(transforms[name] - identity))
                        model.pre_adapter.bias.copy_(bias)
                model.requires_grad_(False).eval()
                rows = fd.predictions(model, tokenizer, val, ids, args.micro_batch_size,
                                      torch.device(args.device), args.max_tokens)
                scores[name] = fd.metrics(rows)
            results.append(dict(file=str(path), dataset=train.dataset, in_channels=channels,
                                array_blocks=channels // 128, day=day, split="val", trial_ids=ids,
                                geometry=geometry, scores=scores))
    return results


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--parts", nargs="+", choices=("raw", "w2", "polar"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-only", action="store_true", help="Polar scoring is always validation-only")
    p.add_argument("--subjects", nargs="+", choices=tuple(DATASETS), default=["t15", "t12"])
    for subject, year in (("t15", 25), ("t12", 24)):
        p.add_argument(f"--{subject}-cache", type=Path, default=ROOT / f"data/processed/{subject}_b2t{year}_cache.h5")
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--ridge", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--w2-dir", type=Path, default=ROOT / "results/mechinterp/phase2/drift_workshop_controls")
    p.add_argument("--rebuild-w2", action="store_true",
                   help="Recreate pair-resolved T15 W2 files under --out using original W2 M0 and manifold assets")
    p.add_argument("--asset-root", type=Path, default=ROOT)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--affine", type=Path, nargs="+", help="Benchmark day*.pt or {weight|delta_weight,bias} files")
    p.add_argument("--affine-day", type=int, help="Day for a bare saved affine weight without day metadata")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--micro-batch-size", type=int, default=2)
    return p


def run(args):
    if min(args.n_boot, args.n_perm, args.max_tokens, args.micro_batch_size) < 1 or args.seed < 0:
        raise ValueError("Expected positive run sizes and nonnegative seed")
    args.out.mkdir(parents=True, exist_ok=True)
    resampling = dict(n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed)
    if "raw" in args.parts:
        for subject in args.subjects:
            result = raw_drift(getattr(args, subject + "_cache"), subject, args.top_k, args.ridge, resampling)
            write_json(args.out / f"raw_{subject}.json", result)
    if "w2" in args.parts:
        directory = args.w2_dir
        if args.rebuild_w2:
            import torch
            from drift_workshop_controls import load_sessions, run_w2
            directory = args.out / "pair_resolved_w2"
            directory.mkdir(exist_ok=True)
            if args.device == "cuda":
                torch.set_float32_matmul_precision("highest")  # match the original W2 entry point
            data = load_sessions("t15", args.asset_root, directory, torch.device(args.device))
            run_w2(data, "t15", directory)
        result = [refit_w2(directory / f"w2_t15_r{r}.json", resampling) for r in (0, 4, 8)]
        if args.rebuild_w2:
            for record in result:
                original_path = args.w2_dir / f"w2_t15_r{record['rank']}.json"
                archive = json.loads(original_path.read_text())
                record["original_archive"] = dict(file=str(original_path), beta=archive["beta_geo"],
                                                  ci95=archive["beta_geo_ci95"])
                record["rebuild_beta_difference"] = record["all_pairs"]["beta"] - archive["beta_geo"]
        write_json(args.out / "w2_t15_hiatus.json", result)
    if "polar" in args.parts:
        write_json(args.out / "polar_wer.json", score_polar(args))


if __name__ == "__main__":
    run(parser().parse_args())

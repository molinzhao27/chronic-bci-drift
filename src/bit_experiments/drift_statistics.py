"""Calendar lag-bin slopes, session bootstrap intervals and date permutation tests."""
import math

import numpy as np


class UndefinedSlope(ValueError):
    """The observed trajectory or resampling distribution cannot identify a log slope."""


def binned_msd(lags, squared_distances, edges, weights=None):
    """Arithmetic mean lag and squared geodesic distance per nonempty [lo, hi) bin."""
    lag = np.asarray(lags)
    d2 = np.asarray(squared_distances)
    edges = np.asarray(edges)
    if lag.shape != d2.shape or np.any(d2 < 0) or not np.all(np.isfinite(d2)):
        raise ValueError("Expected a finite, nonnegative squared distance per pair")
    if np.any(np.diff(edges) <= 0) or np.any(lag < edges[0]) or np.any(lag >= edges[-1]):
        raise ValueError("Lag bin edges must increase and cover every observed lag")
    weights = np.ones_like(lag) if weights is None else weights
    idx = np.searchsorted(edges, lag, side="right") - 1

    def sums(w):
        return np.bincount(idx, weights=w, minlength=len(edges) - 1)

    counts, sum_dt, sum_d2 = sums(weights), sums(weights * lag), sums(weights * d2)
    return [
        {
            "lo": int(edges[k]),
            "hi": int(edges[k + 1]),
            "n_pairs": int(counts[k]),
            "mean_days": sum_dt[k] / counts[k],
            "mean_geo_msd": sum_d2[k] / counts[k],
        }
        for k in np.flatnonzero(counts)
    ]


def beta_geo(bins):
    if len(bins) < 2 or any(b["mean_geo_msd"] <= 0 for b in bins):
        return float("nan")
    # Equal weight for each occupied lag bin.
    x = np.log([b["mean_days"] for b in bins])
    y = np.log([b["mean_geo_msd"] for b in bins])
    centered = x - x.mean()
    return float(centered @ (y - y.mean()) / (centered @ centered))


def pair_statistics(dates, squared, edges, *, n_boot=2000, n_perm=1000, seed=42, strata=None):
    """Moving-block bootstrap over endpoints and a one-sided shuffled-date test.

    Each bootstrap keeps the actual dates and distances of the sampled sessions.
    Endpoint multiplicities weight every original pair. Duplicate copies of the
    same session do not generate a positive-lag pair. Date permutations condition
    on the already fitted trajectory.
    """
    dates = np.asarray(dates)
    if len(dates) < 3 or np.any(np.diff(dates) <= 0):
        raise ValueError("Expected at least three strictly increasing calendar dates")
    n = len(dates)
    i, j = np.triu_indices(n, 1)
    squared = np.asarray(squared)
    if squared.shape != i.shape or n_boot < 1 or n_perm < 1:
        raise ValueError("Expected one distance per session pair and positive resampling counts")
    if strata is not None:
        strata = np.asarray(strata)
        if strata.shape != dates.shape:
            raise ValueError("Expected one stratum per date")
        keep = strata[i] == strata[j]
        i, j, squared = i[keep], j[keep], squared[keep]
    lags = dates[j] - dates[i]
    bins = binned_msd(lags, squared, edges)
    beta = beta_geo(bins)
    if not np.isfinite(beta):
        raise UndefinedSlope("Need positive MSD in at least two occupied lag bins to estimate beta_geo")

    rng = np.random.default_rng(seed)
    block = max(1, round(n ** (1 / 3)))
    boot = []
    for _ in range(n_boot):
        starts = rng.integers(n, size=math.ceil(n / block))
        sample = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        freq = np.bincount(sample, minlength=n)
        slope = beta_geo(binned_msd(lags, squared, edges, freq[i] * freq[j]))
        if np.isfinite(slope):
            boot.append(slope)
    if len(boot) < 0.95 * n_boot:
        raise UndefinedSlope("Too few defined block-bootstrap slopes for a percentile interval")
    null = []
    for _ in range(n_perm):
        if strata is None:
            shuffled = rng.permutation(dates)
        else:
            shuffled = dates.copy()
            for group in np.unique(strata):
                mask = strata == group
                shuffled[mask] = rng.permutation(dates[mask])
        slope = beta_geo(binned_msd(np.abs(shuffled[j] - shuffled[i]), squared, edges))
        if not np.isfinite(slope):
            raise UndefinedSlope("Undefined slope in the shuffled-date null")
        null.append(slope)
    # Finite randomization test including the observed assignment. The exhaustive
    # n! tail probability is not estimated as exceedances / n_perm.
    exceed = int(np.count_nonzero(np.asarray(null) >= beta))
    return {
        "bins": bins,
        "beta_geo": beta,
        "n_pairs": len(i),
        "n_days": n,
        "block_length_sessions": block,
        "bootstrap_replicates": n_boot,
        "valid_bootstrap_replicates": len(boot),
        "beta_geo_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "n_permutations": n_perm,
        "null_ge_observed": exceed,
        "p_greater": (exceed + 1) / (n_perm + 1),
        "permutation_method": "one-sided randomization rank (1 + exceedances) / (1 + permutations)",
        "null_beta_geo": null,
        "seed": seed,
    }

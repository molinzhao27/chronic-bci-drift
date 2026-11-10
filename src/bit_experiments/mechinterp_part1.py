"""Mechanistic interpretability, Phase 1 Part I: what the encoders represent (docs/MECH_INTERP.md §4 Part I).

Three analyses on per-frame encoder features (100 ms NDT patch tokens, BIT-val, from scripts/mechinterp_features.py)
and arm A's CTC frame labels (which favour arm A):

- **I0, layer-wise phoneme probe:** a linear multinomial probe on labelled non-SIL frames (39 classes), 5-fold
  cross-validation grouped by trial, L2 chosen inside each training fold (one inner split by trial). Accuracy,
  majority baseline, and information in bits (held-out log-loss improvement over the training fold's class prior).
- **I1, articulatory geometry:** the 39 phoneme centroids, their correlation-distance RDM, its Spearman correlation
  with an articulatory-feature RDM (ARTICULATORY below), a Mantel permutation p (phoneme labels permuted), a
  trial-bootstrap CI, and a partial Spearman controlling for a phoneme-frequency RDM (|log frequency difference|).
- **I3, coarticulation:** from frames inside phoneme j (not SIL, not the first or last frame of its segment),
  decode the previous, next and next+1 phoneme (SIL skipped). Gain = held-out bits of (features + current one-hot)
  minus bits of (current one-hot alone, the bigram baseline), both fit on training folds.

Every fit splits by trial (frames within a trial are autocorrelated, lag-1 ~0.98), and every CI resamples trials:
per-trial sums of each statistic are kept, so one shared [B, n_trials] matrix of resampling counts gives paired
bootstrap CIs for any difference between representations.

numpy + torch (CPU), Python 3.10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

# ------------------------------------------------------------------------------------------------ phoneme inventory

# external/bit/vocab.json minus BLANK (id 0) and SIL (id 40): class c is vocab id c + 1.
PHONEMES = ("AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY",
            "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y",
            "Z", "ZH")
N_PHON = 39
SIL_CLASS = 39   # frame label class of SIL in labels_val.npz
SIL_ID = 40      # vocab id of SIL in the packed label sequences

# ------------------------------------------------------------------------------------------------ articulatory table
#
# Standard ARPAbet (General American) feature table. Consonants: place, manner, voicing. Vowels: height and backness
# on IPA scales, rounding, diphthong and rhotic flags; diphthongs are coded by their onset (EY [e], AY [a], AW [a],
# OW [o], OY [ɔ]); AH covers [ʌ] and schwa and is coded as a mid central vowel; R is a postalveolar approximant.
#
# Distance (weighted feature distance, every pair in [0, 1]):
#   consonant-consonant: (d_place + d_manner + d_voice) / 3, where
#     d_place  = 0 same place; 0.5 different place on the same major articulator (labial: bilabial, labiodental,
#                labial-velar; coronal: dental, alveolar, postalveolar; dorsal: palatal, velar, labial-velar);
#                1 otherwise (glottal shares no articulator);
#     d_manner = 0 same; 0.5 affricate vs stop, affricate vs fricative, lateral vs central approximant; 1 otherwise;
#     d_voice  = 0 / 1;
#   vowel-vowel: (|dheight| / 6 + |dbackness| / 4 + d_round + d_diphthong + d_rhotic) / 5, with height 0 (close) ..
#     6 (open) and backness 0 (front) .. 4 (back);
#   consonant-vowel: 1.

CONSONANTS = {  # phoneme: (place, manner, voiced)
    "P": ("bilabial", "stop", 0), "B": ("bilabial", "stop", 1), "M": ("bilabial", "nasal", 1),
    "F": ("labiodental", "fricative", 0), "V": ("labiodental", "fricative", 1),
    "TH": ("dental", "fricative", 0), "DH": ("dental", "fricative", 1),
    "T": ("alveolar", "stop", 0), "D": ("alveolar", "stop", 1), "N": ("alveolar", "nasal", 1),
    "S": ("alveolar", "fricative", 0), "Z": ("alveolar", "fricative", 1), "L": ("alveolar", "lateral", 1),
    "SH": ("postalveolar", "fricative", 0), "ZH": ("postalveolar", "fricative", 1),
    "CH": ("postalveolar", "affricate", 0), "JH": ("postalveolar", "affricate", 1),
    "R": ("postalveolar", "approximant", 1),
    "Y": ("palatal", "approximant", 1),
    "K": ("velar", "stop", 0), "G": ("velar", "stop", 1), "NG": ("velar", "nasal", 1),
    "W": ("labial-velar", "approximant", 1),
    "HH": ("glottal", "fricative", 0),
}
ARTICULATOR = {"bilabial": {"labial"}, "labiodental": {"labial"}, "dental": {"coronal"}, "alveolar": {"coronal"},
               "postalveolar": {"coronal"}, "palatal": {"dorsal"}, "velar": {"dorsal"},
               "labial-velar": {"labial", "dorsal"}, "glottal": set()}
NEAR_MANNER = {frozenset({"affricate", "stop"}), frozenset({"affricate", "fricative"}),
               frozenset({"lateral", "approximant"})}
VOWELS = {  # phoneme: (height 0 close..6 open, backness 0 front..4 back, round, diphthong, rhotic)
    "IY": (0, 0, 0, 0, 0), "IH": (1, 1, 0, 0, 0), "EY": (2, 0, 0, 1, 0), "EH": (4, 0, 0, 0, 0),
    "AE": (5, 0, 0, 0, 0), "AA": (6, 4, 0, 0, 0), "AO": (4, 4, 1, 0, 0), "AH": (3, 2, 0, 0, 0),
    "UH": (1, 3, 1, 0, 0), "UW": (0, 4, 1, 0, 0), "OW": (2, 4, 1, 1, 0), "AW": (6, 2, 0, 1, 0),
    "AY": (6, 1, 0, 1, 0), "OY": (4, 4, 1, 1, 0), "ER": (3, 2, 0, 0, 1),
}
assert set(CONSONANTS) | set(VOWELS) == set(PHONEMES) and not set(CONSONANTS) & set(VOWELS)


def articulatory_distance(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if (a in VOWELS) != (b in VOWELS):
        return 1.0
    if a in VOWELS:
        va, vb = VOWELS[a], VOWELS[b]
        return (abs(va[0] - vb[0]) / 6 + abs(va[1] - vb[1]) / 4 + sum(va[i] != vb[i] for i in (2, 3, 4))) / 5
    (pa, ma, xa), (pb, mb, xb) = CONSONANTS[a], CONSONANTS[b]
    d_place = 0.0 if pa == pb else (0.5 if ARTICULATOR[pa] & ARTICULATOR[pb] else 1.0)
    d_manner = 0.0 if ma == mb else (0.5 if frozenset({ma, mb}) in NEAR_MANNER else 1.0)
    return (d_place + d_manner + float(xa != xb)) / 3


def articulatory_rdm() -> np.ndarray:
    return np.array([[articulatory_distance(a, b) for b in PHONEMES] for a in PHONEMES])


def is_vowel() -> np.ndarray:
    return np.array([p in VOWELS for p in PHONEMES])


def frequency_rdm(counts: np.ndarray) -> np.ndarray:
    """|log f_i - log f_j| for phoneme occurrence counts f (> 0)."""
    lf = np.log(np.asarray(counts, float))
    return np.abs(lf[:, None] - lf[None, :])


# ------------------------------------------------------------------------------------------------ labels and frames

def segments(trial: np.ndarray, token: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position within segment, segment length) for every frame; a segment is a maximal run of frames with the
    same (trial, label token). Unlabelled frames (token < 0) form their own runs."""
    key = trial.astype(np.int64) * 100_000 + token.astype(np.int64)
    new = np.r_[True, key[1:] != key[:-1]]
    sid = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    pos = np.arange(len(key)) - start[sid]
    return pos, np.bincount(sid)[sid]


def interior_speech(y: np.ndarray, trial: np.ndarray, token: np.ndarray) -> np.ndarray:
    """Labelled non-SIL frames that are neither the first nor the last frame of their phoneme segment."""
    pos, length = segments(trial, token)
    return (y >= 0) & (y < N_PHON) & (token >= 0) & (pos > 0) & (pos < length - 1)


def neighbour_classes(phonemes: Sequence[int], offset: int) -> np.ndarray:
    """For each position k of a label sequence (vocab ids, SIL = 40), the class (vocab id - 1) of the |offset|-th
    non-SIL phoneme before (offset < 0) or after (offset > 0) k; -1 if there is none."""
    ph = np.asarray(phonemes)
    real = np.flatnonzero(ph != SIL_ID)
    out = np.full(len(ph), -1, np.int64)
    for k in range(len(ph)):
        if offset > 0:
            nxt = real[real > k]
            if len(nxt) >= offset:
                out[k] = ph[nxt[offset - 1]] - 1
        else:
            prv = real[real < k]
            if len(prv) >= -offset:
                out[k] = ph[prv[offset]] - 1
    return out


def frame_neighbours(trial: np.ndarray, token: np.ndarray, phonemes: np.ndarray, offsets_: np.ndarray,
                     offset: int) -> np.ndarray:
    """neighbour_classes of each frame's label token (-1 for unlabelled frames or when there's no neighbour)."""
    out = np.full(len(trial), -1, np.int64)
    for t in np.unique(trial):
        f = np.flatnonzero((trial == t) & (token >= 0))
        if len(f):
            nb = neighbour_classes(phonemes[offsets_[t]:offsets_[t + 1]], offset)
            out[f] = nb[token[f]]
    return out


def phoneme_counts(phonemes: np.ndarray) -> np.ndarray:
    """Occurrences of each of the 39 phonemes in packed label sequences (vocab ids; SIL and others ignored)."""
    ph = np.asarray(phonemes).astype(np.int64)
    ph = ph[(ph >= 1) & (ph <= N_PHON)]
    return np.bincount(ph - 1, minlength=N_PHON)


# ------------------------------------------------------------------------------------------------ folds and bootstrap

def trial_folds(n_trials: int, n_folds: int, seed: int) -> np.ndarray:
    """Fold index of every trial (balanced, seeded)."""
    perm = np.random.default_rng(seed).permutation(n_trials)
    fold = np.empty(n_trials, np.int64)
    fold[perm] = np.arange(n_trials) % n_folds
    return fold


def bootstrap_counts(n_trials: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n_trials] resampling multiplicities (trials drawn with replacement)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_trials, n_trials), minlength=n_trials)
                     for _ in range(n_boot)]).astype(np.float64)


def boot_ratio(counts: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Bootstrap replicates of sum(num) / sum(den) over resampled trials."""
    d = counts @ den
    return (counts @ num) / np.where(d > 0, d, np.nan)


def ci(rep: np.ndarray, level: float = 0.95) -> list[float]:
    """Percentile interval of bootstrap replicates."""
    a = (1 - level) / 2
    rep = rep[np.isfinite(rep)]
    return [float(np.quantile(rep, a)), float(np.quantile(rep, 1 - a))]


def ci_bc(rep: np.ndarray, point: float, level: float = 0.95) -> list[float]:
    """Bias-corrected percentile interval (Efron 1987): the percentile levels shift by z0 = Phi^-1(share of
    replicates below the point estimate). Used for RSA r, whose replicates are biased down (a resample has ~63%
    unique trials, so its centroids are noisier and its RDM correlations attenuated)."""
    from scipy.stats import norm
    rep = rep[np.isfinite(rep)]
    B = len(rep)
    share = ((rep < point).sum() + 0.5 * (rep == point).sum()) / B
    z0 = norm.ppf(np.clip(share, 1 / (2 * B), 1 - 1 / (2 * B)))
    za = norm.ppf((1 - level) / 2)
    lo, hi = norm.cdf(2 * z0 + za), norm.cdf(2 * z0 - za)
    return [float(np.quantile(rep, lo)), float(np.quantile(rep, hi))]


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values (step-down, monotone)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


# ------------------------------------------------------------------------------------------------ logistic probes

@dataclass
class Fit:
    W: torch.Tensor   # [D, K]
    b: torch.Tensor   # [K]


def fit_logreg(X: torch.Tensor, y: torch.Tensor, n_classes: int, pen: torch.Tensor, init: Fit | None = None,
               max_iter: int = 500, tol: float = 1e-5) -> Fit:
    """Multinomial logistic regression: mean cross-entropy + sum_j pen[j] * ||W_j||^2 (bias unpenalised), L-BFGS
    (strong Wolfe), full batch. pen: per-input-column penalty [D]."""
    D = X.shape[1]
    W = (init.W.clone() if init is not None else torch.zeros(D, n_classes, dtype=X.dtype)).requires_grad_(True)
    b = (init.b.clone() if init is not None else torch.zeros(n_classes, dtype=X.dtype)).requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20, tolerance_grad=tol,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")
    pen = pen[:, None]

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, y) + (pen * W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return Fit(W.detach(), b.detach())


def log_probs(fit: Fit, X: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.log_softmax(X @ fit.W + fit.b, dim=1)


def mean_nll(fit: Fit, X: torch.Tensor, y: torch.Tensor) -> float:
    lp = log_probs(fit, X)
    return float(-lp[torch.arange(len(y)), y].mean())


LAMBDAS = (100.0, 10.0, 1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5)   # L2 grid on z-scored inputs, strong -> weak (path)


def select_and_fit(X: torch.Tensor, y: torch.Tensor, inner_val: np.ndarray, n_classes: int, pen_of, init: Fit | None,
                   lambdas: Sequence[float] = LAMBDAS, patience: int = 2,
                   tol: float = 1e-4, return_inner: bool = False) -> tuple:
    """Choose lambda on one inner split of the training fold (inner_val: boolean over its rows; the path runs from
    strong to weak penalty with warm starts, stopping after `patience` steps worse than the best by more than `tol`
    nats, so a flat stretch at strong penalties doesn't stop it), then refit on the whole training fold at the
    chosen lambda. pen_of(lam) -> per-column penalty. Returns (fit, lambda, inner losses), plus the inner-train fit
    at the chosen lambda with return_inner (a warm start for a nested model that must not see the inner split)."""
    tr, va = torch.from_numpy(~inner_val), torch.from_numpy(inner_val)
    Xt, yt, Xv, yv = X[tr], y[tr], X[va], y[va]
    cur, best, losses, worse = init, None, [], 0
    for lam in lambdas:
        cur = fit_logreg(Xt, yt, n_classes, pen_of(lam), cur)
        losses.append(mean_nll(cur, Xv, yv))
        if best is None or losses[-1] < best[2]:
            best = (lam, cur, losses[-1])
        if losses[-1] > best[2] + tol:
            worse += 1
            if worse >= patience:
                break
        else:
            worse = 0
    lam, start, _ = best
    if return_inner:
        return fit_logreg(X, y, n_classes, pen_of(lam), start), lam, losses, start
    return fit_logreg(X, y, n_classes, pen_of(lam), start), lam, losses


def standardise(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return (torch.from_numpy(((Xtr - mu) / sd).astype(np.float32)),
            torch.from_numpy(((Xte - mu) / sd).astype(np.float32)))


def one_hot(c: np.ndarray, k: int = N_PHON) -> np.ndarray:
    out = np.zeros((len(c), k), np.float32)
    out[np.arange(len(c)), c] = 1
    return out


def class_prior(y: np.ndarray, k: int) -> np.ndarray:
    n = np.bincount(y, minlength=k) + 0.5
    return n / n.sum()


LN2 = math.log(2)


def cv_probe(X: np.ndarray, y: np.ndarray, trial: np.ndarray, fold_of_trial: np.ndarray, n_classes: int,
             inner_seed: int, inner_frac: float = 0.2, lambdas: Sequence[float] = LAMBDAS,
             base: np.ndarray | None = None) -> dict:
    """Cross-validated linear probe, grouped by trial. X [N, D] features (or None-width when only `base` is used),
    y [N] classes, trial [N] trial ids (0..T-1). With `base` [N] (current-phoneme class), the probe also gets the
    base one-hot, whose penalty is fixed at the base-only model's lambda chosen in the same fold (I3); the result then
    includes the base-only model's held-out log-probs. Returns per-frame held-out arrays: fold, ll (natural log p of
    the true class), ll_prior (training-fold class prior), ll_base (if base), pred, and the chosen lambdas."""
    N = len(y)
    out = {"ll": np.zeros(N), "ll_prior": np.zeros(N), "pred": np.zeros(N, np.int64), "lam": [], "lam_base": [],
           "inner_losses": []}
    if base is not None:
        out["ll_base"] = np.zeros(N)
    fold = fold_of_trial[trial]
    yt_all = torch.from_numpy(y.astype(np.int64))
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        tr_trials = np.unique(trial[tr])
        rng = np.random.default_rng(inner_seed + int(f))
        inner_trials = rng.choice(tr_trials, max(1, int(round(inner_frac * len(tr_trials)))), replace=False)
        inner_val = np.isin(trial[tr], inner_trials)
        ytr, yte = yt_all[torch.from_numpy(tr)], y[te]
        prior = class_prior(y[tr], n_classes)
        out["ll_prior"][te] = np.log(prior[yte])
        cols = []
        if X is not None:
            Xtr, Xte = standardise(X[tr], X[te])
            cols.append((Xtr, Xte))
        init = None
        if base is not None:
            Btr, Bte = torch.from_numpy(one_hot(base[tr])), torch.from_numpy(one_hot(base[te]))
            # the base model is cheap (one-hot), so its lambda is searched over the whole grid: an early-stopped path
            # can stall at a strong penalty (a bump near the prior), leaving a near-prior baseline whose bigram
            # information the features would then be credited with
            bfit, lam_b, _, binner = select_and_fit(Btr, ytr, inner_val, n_classes,
                                                    lambda lam: torch.full((N_PHON,), lam), None, lambdas,
                                                    patience=len(lambdas), return_inner=True)
            lp = log_probs(bfit, Bte).numpy()
            out["ll_base"][te] = lp[np.arange(len(yte)), yte]
            out["lam_base"].append(lam_b)
            if X is None:
                out["ll"][te] = out["ll_base"][te]
                out["pred"][te] = lp.argmax(1)
                continue
            Dx = cols[0][0].shape[1]
            Xtr = torch.cat([cols[0][0], Btr], 1)
            Xte = torch.cat([cols[0][1], Bte], 1)
            # warm start from the base model fit on the inner-train trials only: the full model's lambda path is
            # scored on the inner split, so its start mustn't have seen it
            init = Fit(torch.cat([torch.zeros(Dx, n_classes), binner.W], 0), binner.b.clone())

            def pen_of(lam, Dx=Dx, lam_b=lam_b):
                return torch.cat([torch.full((Dx,), lam), torch.full((N_PHON,), lam_b)])
        else:
            Xtr, Xte = cols[0]

            def pen_of(lam, D=Xtr.shape[1]):
                return torch.full((D,), lam)
        fit, lam, losses = select_and_fit(Xtr, ytr, inner_val, n_classes, pen_of, init, lambdas)
        lp = log_probs(fit, Xte).numpy()
        out["ll"][te] = lp[np.arange(len(yte)), yte]
        out["pred"][te] = lp.argmax(1)
        out["lam"].append(lam)
        out["inner_losses"].append(losses)
    return out


def per_trial_sums(values: np.ndarray, trial: np.ndarray, n_trials: int) -> np.ndarray:
    return np.bincount(trial, weights=values, minlength=n_trials)


def probe_summary(res: dict, y: np.ndarray, trial: np.ndarray, n_trials: int, counts: np.ndarray) -> dict:
    """I0 statistics with trial-bootstrap CIs; keeps the per-trial sums for paired contrasts."""
    n = per_trial_sums(np.ones(len(y)), trial, n_trials)
    correct = per_trial_sums((res["pred"] == y).astype(float), trial, n_trials)
    bits = per_trial_sums((res["ll"] - res["ll_prior"]) / LN2, trial, n_trials)
    acc_b, bits_b = boot_ratio(counts, correct, n), boot_ratio(counts, bits, n)
    return {"acc": float(correct.sum() / n.sum()), "acc_ci": ci(acc_b),
            "bits": float(bits.sum() / n.sum()), "bits_ci": ci(bits_b), "lambdas": res["lam"],
            "_trial": {"n": n, "correct": correct, "bits": bits}}


# ------------------------------------------------------------------------------------------------ RSA (I1)

def class_sums(X: np.ndarray, y: np.ndarray, trial: np.ndarray, n_trials: int,
               k: int = N_PHON) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial per-class feature sums [T, k, D] (float64) and counts [T, k] for frames with 0 <= y < k."""
    m = (y >= 0) & (y < k)
    idx = torch.from_numpy((trial[m].astype(np.int64) * k + y[m].astype(np.int64)))
    S = torch.zeros(n_trials * k, X.shape[1], dtype=torch.float64)
    S.index_add_(0, idx, torch.from_numpy(np.asarray(X[m], np.float64)))
    C = np.bincount(idx.numpy(), minlength=n_trials * k).reshape(n_trials, k).astype(np.float64)
    return S.numpy().reshape(n_trials, k, -1), C


def corr_rdm(centroids: np.ndarray) -> np.ndarray:
    """Correlation-distance RDM(s) of centroids [..., k, D], after removing the mean centroid (the pattern shared by
    all phonemes) from each feature."""
    c = centroids - centroids.mean(-2, keepdims=True)
    c = c - c.mean(-1, keepdims=True)
    c = c / np.linalg.norm(c, axis=-1, keepdims=True)
    return 1 - c @ np.swapaxes(c, -1, -2)


def upper(m: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(m.shape[-1], 1)
    return m[..., iu[0], iu[1]]


def rank(v: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis (ties share their mean rank)."""
    from scipy.stats import rankdata
    return rankdata(v, axis=-1)


def pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def partial_r(rxy, rxz, ryz):
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def permutations(n_perm: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(k) for _ in range(n_perm)])


def rsa(rdm: np.ndarray, model: np.ndarray, nuisance: np.ndarray, perms: np.ndarray,
        mask: np.ndarray | None = None) -> dict:
    """Spearman r(neural RDM, model RDM) over the upper triangle (or the pairs in `mask`), its one-sided Mantel
    permutation p (neural RDM's labels permuted), and the partial Spearman controlling for `nuisance` with its
    permutation p."""
    k = rdm.shape[0]
    iu = np.triu_indices(k, 1)
    sel = np.ones(len(iu[0]), bool) if mask is None else upper(mask)
    a, z = rank(upper(model)[sel]), rank(upper(nuisance)[sel])
    n = rank(upper(rdm)[sel])
    r, rz, az = pearson(n, a), pearson(n, z), pearson(a, z)
    pr = partial_r(r, rz, az)
    # permuted neural RDMs: entry (i, j) -> rdm[pi(i), pi(j)], re-ranked over the selected pairs
    pi, pj = perms[:, iu[0][sel]], perms[:, iu[1][sel]]
    nper = rank(rdm[pi, pj])
    rp, rzp = pearson(nper, a[None]), pearson(nper, z[None])
    prp = partial_r(rp, rzp, az)
    return {"r": float(r), "p_mantel": float((1 + (rp >= r).sum()) / (1 + len(perms))),
            "r_partial": float(pr), "p_partial": float((1 + (prp >= pr).sum()) / (1 + len(perms))),
            "r_nuisance": float(rz)}


def boot_rdm_vectors(S: np.ndarray, C: np.ndarray, counts: np.ndarray, chunk: int = 50) -> np.ndarray:
    """Upper-triangle correlation-distance RDMs [B, k(k-1)/2] with centroids recomputed from resampled trials."""
    T, k, D = S.shape
    Sf = S.reshape(T, k * D)
    out = []
    for s in range(0, len(counts), chunk):
        w = counts[s:s + chunk]
        with np.errstate(invalid="ignore", divide="ignore"):
            cent = (w @ Sf).reshape(len(w), k, D) / (w @ C)[..., None]
            out.append(upper(corr_rdm(cent)))
    return np.concatenate(out)


def boot_stats(vecs: np.ndarray, model: np.ndarray, nuisance: np.ndarray,
               mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Spearman r and partial r of each bootstrap RDM vector with the model RDM (over the pairs in `mask`)."""
    sel = np.ones(vecs.shape[1], bool) if mask is None else upper(mask)
    a, z = rank(upper(model)[sel]), rank(upper(nuisance)[sel])
    az = pearson(a, z)
    with np.errstate(invalid="ignore"):
        n = rank(vecs[:, sel])
        r, rz = pearson(n, a[None]), pearson(n, z[None])
        pr = partial_r(r, rz, az)
    bad = ~np.isfinite(vecs[:, sel]).all(1)
    r[bad], pr[bad] = np.nan, np.nan
    return r, pr


def boot_rsa(S: np.ndarray, C: np.ndarray, counts: np.ndarray, model: np.ndarray, nuisance: np.ndarray,
             mask: np.ndarray | None = None, chunk: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap replicates of Spearman r and partial r (over the pairs in `mask`, default all): centroids recomputed
    from resampled trials."""
    return boot_stats(boot_rdm_vectors(S, C, counts, chunk), model, nuisance, mask)

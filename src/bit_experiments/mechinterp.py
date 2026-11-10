"""Mechanistic-interpretability helpers (docs/MECH_INTERP.md): word timing from the frame-phoneme labels, the
mapping of target tokens to words, and the temporal-specificity statistics with their permutation nulls.

Time base: the NDT's patch tokens (100 ms), which are also the LLM's neural positions (one projector output per
patch). Word timing comes from arm A's CTC alignment (bit_experiments.phoneme_frames): every label sequence is the
words' phonemes with SIL after every word, so word k owns the non-SIL frames whose label token lies in its stretch.

Evidence matrices are [K words, T frames] with NaN where a frame wasn't measured. The specificity of one trial is
the mean over words of (mean evidence on the word's own frames - mean evidence on the other words' frames). Its
null reassigns the words' frame sets by permutation (all K! when K <= 6, else a seeded sample), which keeps the
evidence and the frame sets and breaks only which word owns which frames.

numpy only (Python 3.10, runs in BIT's environment).
"""

from __future__ import annotations

import itertools
import re
from typing import Callable, Sequence

import numpy as np

SIL = 40  # vocab id of SIL (external/bit/vocab.json; phoneme_frames: SIL after every word)


# ---------------------------------------------------------------- word timing and target tokens

def word_of_label(phonemes: Sequence[int]) -> np.ndarray:
    """Word index of each position of a label sequence: the number of SILs before it (a SIL gets its word's index)."""
    sil = np.asarray(phonemes) == SIL
    return np.concatenate([[0], np.cumsum(sil)[:-1]]).astype(np.int64)


def n_words_of(phonemes: Sequence[int]) -> int:
    return int((np.asarray(phonemes) == SIL).sum())


def word_frames(tokens: Sequence[int], phonemes: Sequence[int]) -> list[np.ndarray]:
    """Frames of each word: frames whose label token belongs to word k and isn't SIL. tokens: frame -> index into
    phonemes (-1 = unlabelled)."""
    ph, tok = np.asarray(phonemes), np.asarray(tokens)
    w = word_of_label(ph)
    fw = np.full(len(tok), -1, np.int64)
    ok = tok >= 0
    fw[ok] = np.where(ph[tok[ok]] == SIL, -1, w[tok[ok]])
    return [np.flatnonzero(fw == k) for k in range(n_words_of(ph))]


def token_words(offsets: Sequence[tuple[int, int]], text: str) -> np.ndarray:
    """Word index (whitespace words of `text`) of each token, from its character offsets; -1 for a token with no
    character of a word (e.g. EOS). A token belongs to the word of its first non-space character."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    owner = np.full(len(text) + 1, -1, np.int64)
    for k, (a, b) in enumerate(spans):
        owner[a:b] = k
    out = np.full(len(offsets), -1, np.int64)
    for i, (a, b) in enumerate(offsets):
        for c in range(max(0, a), min(b, len(text))):
            if owner[c] >= 0:
                out[i] = owner[c]
                break
    return out


# ---------------------------------------------------------------- statistics on [K, T] evidence

def zscore_rows(x: np.ndarray) -> np.ndarray:
    """Each row standardised over its finite entries (NaN stays NaN; a constant row becomes 0)."""
    mu = np.nanmean(x, axis=1, keepdims=True)
    sd = np.nanstd(x, axis=1, keepdims=True)
    return (x - mu) / np.where(sd > 0, sd, 1.0)


def specificity(ev: np.ndarray, frames: Sequence[np.ndarray], rows: Sequence[int] | None = None,
                offset: int = 0) -> float:
    """Mean over words k (all, or `rows`) of (mean ev[k] on frames[k + offset] - mean ev[k] on every other word's
    frames), over finite entries. offset 0 = the word's own frames; +1 = the next word's. Words lacking either side
    are skipped; NaN if none counts."""
    vals = []
    for k in (range(len(frames)) if rows is None else rows):
        t = k + offset
        if not 0 <= t < len(frames):
            continue
        other = np.concatenate([f for j, f in enumerate(frames) if j != t] or [np.zeros(0, np.int64)])
        a, b = ev[k, frames[t]], ev[k, other]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size and b.size:
            vals.append(a.mean() - b.mean())
    return float(np.mean(vals)) if vals else float("nan")


def peak_hit_rate(ev: np.ndarray, frames: Sequence[np.ndarray], dilate: int = 1,
                  rows: Sequence[int] | None = None) -> float:
    """Share of words (all, or `rows`; with own frames and a finite row) whose evidence peaks within `dilate` frames
    of their own frames."""
    hits = []
    for k in (range(len(frames)) if rows is None else rows):
        own, row = frames[k], ev[k]
        if not own.size or not np.isfinite(row).any():
            continue
        t = int(np.nanargmax(row))
        hits.append(bool(np.any(np.abs(own - t) <= dilate)))
    return float(np.mean(hits)) if hits else float("nan")


def permutations(k: int, n_perm: int, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Every permutation of range(k) when k <= 6 (exact null), else n_perm seeded draws."""
    if k <= 6:
        return list(itertools.permutations(range(k)))
    return [tuple(rng.permutation(k)) for _ in range(n_perm)]


def with_null(stat: Callable[..., float], ev: np.ndarray, frames: Sequence[np.ndarray], n_perm: int,
              rng: np.random.Generator, **kw) -> tuple[float, float]:
    """(stat on the true word -> frames assignment, its mean over permuted assignments); kw go to stat (e.g. rows,
    offset: the permutation reassigns every word's frame set, whichever rows are scored)."""
    true = stat(ev, frames, **kw)
    null = [stat(ev, [frames[p] for p in perm], **kw) for perm in permutations(len(frames), n_perm, rng)]
    null = np.asarray([v for v in null if np.isfinite(v)])
    return true, float(null.mean()) if null.size else float("nan")


def centroid_lag(ev: np.ndarray, frames: Sequence[np.ndarray], rows: Sequence[int] | None = None) -> list[float]:
    """Per word (all, or `rows`): (centroid of its positive evidence over frames) - (centre of its own frames), in
    frames."""
    out = []
    for k in (range(len(frames)) if rows is None else rows):
        own = frames[k]
        row = np.nan_to_num(ev[k], nan=0.0).clip(min=0)
        if own.size and row.sum() > 0:
            out.append(float((np.arange(len(row)) * row).sum() / row.sum() - own.mean()))
    return out


def bootstrap_mean(values: Sequence[float], n_boot: int, seed: int, alpha: float = 0.05) -> dict:
    """Mean over units (trials) with a percentile bootstrap CI (resampling units)."""
    v = np.asarray([x for x in values if np.isfinite(x)], np.float64)
    if not v.size:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, (n_boot, v.size))].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(v.size)}


def own_mean(ev: np.ndarray, frames: Sequence[np.ndarray], rows: Sequence[int] | None = None) -> float:
    """Mean over words (all, or `rows`) of the mean of ev[k] on word k's own frames (finite entries)."""
    vals = []
    for k in (range(len(frames)) if rows is None else rows):
        a = ev[k, frames[k]]
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(a.mean())
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_cluster(values: Sequence[float], groups: Sequence, n_boot: int, seed: int, alpha: float = 0.05) -> dict:
    """Mean over units with a cluster bootstrap CI: resample groups (e.g. trials) with replacement, pooling their
    units."""
    v, g = np.asarray(values, np.float64), np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if not v.size:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "clusters": 0}
    ids, inv = np.unique(g, return_inverse=True)
    sums, counts = np.bincount(inv, v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, ids.size, (n_boot, ids.size))
    boots = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(v.size), "clusters": int(ids.size)}


def frame_span(frames: np.ndarray) -> tuple[int, int]:
    """[first, last + 1) of a word's frames."""
    return int(frames.min()), int(frames.max()) + 1


def pick_donors(words: Sequence[Sequence[tuple[str, np.ndarray]]], trial: int, k: int, rng: np.random.Generator,
                len_tol: float = 0.3, same_len_tol: float | None = None) -> dict:
    """Donor word occurrences (trial, index) for word k of `trial`, from the other trials (words[t] = [(string,
    frames)]): `same` (same string; any span length, or within same_len_tol of word k's), `diff` (another string,
    frame span within len_tol of word k's) and `third` (a string differing from both, also length-matched). None
    where no candidate exists. len_tol = same_len_tol = 0: exactly the same span length."""
    w, f = words[trial][k]
    n = np.diff(frame_span(f))[0]
    same, other = [], []
    for t, ws in enumerate(words):
        if t == trial:
            continue
        for j, (wj, fj) in enumerate(ws):
            if not len(fj):
                continue
            nj = np.diff(frame_span(fj))[0]
            if wj == w:
                if same_len_tol is None or abs(nj - n) <= same_len_tol * n:
                    same.append((t, j))
            elif abs(nj - n) <= len_tol * n:
                other.append((t, j))
    out = {"same": same[rng.integers(len(same))] if same else None, "diff": None, "third": None}
    if other:
        out["diff"] = other[rng.integers(len(other))]
        dw = words[out["diff"][0]][out["diff"][1]][0]
        third = [(t, j) for t, j in other if words[t][j][0] != dw]
        out["third"] = third[rng.integers(len(third))] if third else None
    return out


# ---------------------------------------------------------------- per-array timing (B1a)

def window_means(bins: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    """Mean of bins[s:s + width] [C] for every start s (bins [T, C]; every window must lie inside [0, T))."""
    starts = np.asarray(starts)
    if starts.size and (starts.min() < 0 or starts.max() + width > len(bins)):
        raise ValueError("window outside the trial")
    cs = np.concatenate([np.zeros((1, bins.shape[1])), np.cumsum(bins, 0, dtype=np.float64)])
    return (cs[starts + width] - cs[starts]) / width


def halfmax_centroid(curve: Sequence[float], lags: Sequence[float]) -> float:
    """Curve-weighted mean lag over the lags where the curve is >= half its peak (NaN if the peak isn't > 0)."""
    c, x = np.asarray(curve, np.float64), np.asarray(lags, np.float64)
    peak = np.nanmax(c) if np.isfinite(c).any() else np.nan
    if not np.isfinite(peak) or peak <= 0:
        return float("nan")
    sel = c >= peak / 2
    return float((c[sel] * x[sel]).sum() / c[sel].sum())

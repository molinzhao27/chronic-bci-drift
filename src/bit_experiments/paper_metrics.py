"""Paper 1 corpus metrics on BIT-normalized Stage-2 generated text. Rates are fractions."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .textmetrics import align_ref_words_full, cer, char_errors, normalize, wer, word_errors


@dataclass(frozen=True)
class Predictions:
    """One ordered run with the original zero-based split indices from Stage 2."""

    trial_ids: tuple[int, ...]
    refs: tuple[str, ...]
    hyps: tuple[str, ...]
    sha256: str | None = None

    def __post_init__(self):
        if not self.trial_ids or len(self.trial_ids) != len(self.refs) or len(self.refs) != len(self.hyps):
            raise ValueError("predictions require nonempty, equal-length trial IDs, references and hypotheses")
        if any(not isinstance(i, Integral) or i < 0 for i in self.trial_ids):
            raise ValueError("trial IDs must be nonnegative split indices")
        if len(set(self.trial_ids)) != len(self.trial_ids):
            raise ValueError("duplicate trial IDs")


def load_predictions_csv(path: str | Path) -> Predictions:
    """Read Stage-2 decodes without interpreting blank hypotheses or literal 'NA' as missing."""
    data = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)):
        raise ValueError(f"{path}: duplicate column name")

    def column(*aliases):
        matches = [name for name in aliases if name in fields]
        if len(matches) != 1:
            raise ValueError(f"{path}: expected exactly one column from {aliases}")
        return matches[0]

    trial = column("trial", "trial_id")
    reference = column("reference", "ref")
    decoded = column("decoded", "prediction", "hypothesis", "hyp")
    ids, refs, hyps = [], [], []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{path}:{reader.line_num}: incomplete or extra CSV fields")
        ids.append(int(row[trial]))
        refs.append(row[reference])
        hyps.append(row[decoded])
    return Predictions(tuple(ids), tuple(refs), tuple(hyps), hashlib.sha256(data).hexdigest())


def compute_overall_metrics(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    """Minimum edits, with prior-swap's max-hit tie break. S/I/D share the WER denominator."""
    edits = Counter()
    exact = empty = words = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        aligned, insertions = align_ref_words_full(ref, hyp)
        edits.update(status for _, status, _ in aligned)
        edits["ins"] += insertions
        words += len(aligned)
        exact += not insertions and all(status == "ok" for _, status, _ in aligned)
        empty += not normalize(hyp)
    n = len(refs)
    denominator = max(1, words)
    return {
        "n": n, "ref_words": words, "wer": (edits["sub"] + edits["ins"] + edits["del"]) / denominator,
        "cer": cer(refs, hyps), "exact_match_rate": exact / n if n else None,
        "empty_prediction_rate": empty / n if n else None,
        "substitutions": edits["sub"], "insertions": edits["ins"], "deletions": edits["del"],
        "substitution_rate": edits["sub"] / denominator, "insertion_rate": edits["ins"] / denominator,
        "deletion_rate": edits["del"] / denominator,
    }


def compute_novel_word_metrics(refs: Sequence[str], hyps: Sequence[str], train_refs: Iterable[str]) -> dict:
    """Prior-swap summary keys, occurrence denominators and four-decimal reporting precision."""
    vocab = {w for ref in train_refs for w in normalize(ref).split()}
    if not vocab:
        raise ValueError("empty training vocabulary")
    hits = novel_refs = novel_hyps = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        aligned, _ = align_ref_words_full(ref, hyp)
        for word, status, _ in aligned:
            if word not in vocab:
                novel_refs += 1
                hits += status == "ok"
        novel_hyps += sum(w not in vocab for w in normalize(hyp).split())
    return {
        "novel_hits": hits, "novel_n": novel_refs, "novel_outputs": novel_hyps,
        "novel_recall": round(hits / max(1, novel_refs), 4),
        "novel_precision": round(hits / max(1, novel_hyps), 4),
    }


def compute_seen_unseen_breakdown(refs, hyps, train_refs, other_participant_refs=None, *, val_refs=()) -> dict:
    """Partition by own train. The strict subset also excludes own val and other train+val.

    Pass own validation prompts via val_refs, or include them in the supplied additional
    exposure corpus (other_participant_refs). Empty groups have null rates.
    """
    train = set(map(normalize, train_refs))
    groups = {"seen_in_train": [], "unseen_in_train": []}
    if other_participant_refs is not None:
        excluded = train.union(map(normalize, val_refs), map(normalize, other_participant_refs))
        groups["strictly_unseen_cross_participant"] = []
    for ref, hyp in zip(refs, hyps, strict=True):
        key = normalize(ref)
        groups["seen_in_train" if key in train else "unseen_in_train"].append((ref, hyp))
        if other_participant_refs is not None and key not in excluded:
            groups["strictly_unseen_cross_participant"].append((ref, hyp))
    result = {}
    for name, pairs in groups.items():
        r, h = zip(*pairs) if pairs else ((), ())
        result[name] = {"n": len(pairs), "wer": wer(r, h) if pairs else None, "cer": cer(r, h) if pairs else None}
    return result


def compute_session_drift_breakdown(refs, hyps, day_indices) -> dict:
    """Split sorted observed sessions into thirds (extra sessions first), pooling trial counts for WER."""
    totals = defaultdict(Counter)
    for ref, hyp, day in zip(refs, hyps, day_indices, strict=True):
        if not isinstance(day, Integral) or day < 0:
            raise ValueError(f"invalid chronological day index: {day!r}")
        errors, words = word_errors(ref, hyp)
        totals[int(day)].update(errors=errors, words=words, n=1)

    def summary(counts):
        return {"n": counts["n"], "wer": counts["errors"] / max(1, counts["words"]) if counts["n"] else None}

    days = sorted(totals)
    sessions = [{"day_idx": day, **summary(totals[day])} for day in days]
    tertiles = {}
    for name, group in zip(("early", "mid", "late"), np.array_split(days, 3), strict=True):
        pooled = Counter()
        for day in group:
            pooled.update(totals[day])
        tertiles[name] = {"day_indices": group.tolist(), **summary(pooled)}
    rates = [s["wer"] for s in sessions]
    rho = p = None
    if len(set(rates)) > 1:
        if len(days) == 2:
            rho, p = (1.0 if rates[1] > rates[0] else -1.0), 1.0
        else:
            corr = spearmanr(days, rates, alternative="two-sided")
            rho, p = float(corr.statistic), float(corr.pvalue)
    return {"sessions": sessions, "tertiles": tertiles, "spearman": {"rho": rho, "p": p}}


def paired_bootstrap_delta(
    refs: Sequence[str], hyps_a: Predictions, hyps_b: Predictions,
    metric_fn: Callable, n_boot: int = 10_000, seed: int = 0,
) -> dict:
    """Bootstrap metric(b) - metric(a), in native units, with paired trial resampling.

    Pass complete Predictions for both arms so trial IDs and normalized references can be
    verified. CI is percentile-based. Two-sided p doubles the smaller inclusive sign tail.
    metric_fn takes (sampled refs, sampled hypotheses) and returns a scalar corpus score.
    """
    if not isinstance(hyps_a, Predictions) or not isinstance(hyps_b, Predictions):
        raise ValueError("both runs must supply trial IDs and references via Predictions")
    if hyps_a.trial_ids != hyps_b.trial_ids:
        raise ValueError("trial IDs or trial order differ between runs")
    for i, ref, ra, rb in zip(hyps_a.trial_ids, refs, hyps_a.refs, hyps_b.refs, strict=True):
        if not normalize(ref) == normalize(ra) == normalize(rb):
            raise ValueError(f"reference mismatch at trial {i}")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")

    rng = np.random.default_rng(seed)
    n = len(refs)
    a, b = hyps_a.hyps, hyps_b.hyps
    delta = float(metric_fn(refs, b) - metric_fn(refs, a))
    draws = np.empty(n_boot)
    if metric_fn is wer or metric_fn is cer:
        # WER/CER are ratios of sums. Score each utterance once before drawing paired indices.
        count = word_errors if metric_fn is wer else char_errors
        errors_a, lengths = np.array([count(r, h) for r, h in zip(refs, a, strict=True)]).T
        errors_b = np.array([count(r, h)[0] for r, h in zip(refs, b, strict=True)])
        for start in range(0, n_boot, 128):
            batch = draws[start:start + 128]
            indices = rng.integers(0, n, size=(len(batch), n))
            den = np.maximum(1, lengths[indices].sum(axis=1))
            batch[:] = errors_b[indices].sum(axis=1) / den - errors_a[indices].sum(axis=1) / den
    else:
        for k in range(n_boot):
            indices = rng.integers(0, n, size=n)
            r = [refs[i] for i in indices]
            draws[k] = metric_fn(r, [b[i] for i in indices]) - metric_fn(r, [a[i] for i in indices])
    p = min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return {"delta": delta, "ci95": np.percentile(draws, [2.5, 97.5]).tolist(), "p": float(p)}

"""Gate-0 streaming evaluation and metrics for FETTUCCINE-Whisper (Paper 1, v2 audited).

Implements prefix-causal chunk streaming policies with strict committed-prefix
locking, pre-softmax AlignAtt on Whisper's canonical alignment heads, optional
unmasked <EOS>/<|nocaptions|> empty-start testing, standard simultaneous-ASR
stability/latency metrics (Normalized Erasure, UPWR, stratified aligned UPL,
speech-span LAAL, capped WER, catastrophic rate, premature emission,
partial-prefix over-generation), and streaming prefix-ED retrospective edit scoring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from .textmetrics import aligned_indices, char_errors, normalize

# Day-25 microphone calibration offsets (results/mechinterp/phase1/alignment_day025.md):
# non-final words lead mic offset by ~490-560 ms (overall median -430 ms);
# utterance-final word lags mic offset by +140 ms due to trailing CTC blank split.
NEURAL_TO_MIC_OFFSET_ALL_MS = 430.0
NEURAL_TO_MIC_OFFSET_NONFINAL_MS = 510.0
NEURAL_TO_MIC_OFFSET_FINAL_MS = -140.0

# Canonical monotonic alignment heads for openai/whisper-base.en
DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS = ((3, 3), (4, 7), (5, 1), (5, 5), (5, 7))
WHISPER_NO_SPEECH_ID = 50361  # <|nocaptions|> in whisper-base.en


def lcp_length(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def prefix_edit_distance(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    """Streaming prefix edit distance: min_{0 <= m <= |ref|} ED(ref[:m], hyp)."""
    n, m = len(hyp_words), len(ref_words)
    if n == 0:
        return 0
    if m == 0:
        return n
    prev = list(range(m + 1))
    # Initialize row 0: ED(ref[:j], empty) = j, wait: we want min over j of ED(ref[:j], hyp)
    # Standard DP where dp[i][j] = ED(hyp[:i], ref[:j]), then min_j dp[n][j].
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        hi = hyp_words[i - 1]
        for j in range(1, m + 1):
            cost = 0 if hi == ref_words[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return int(min(prev))


def token_word_boundaries(tokenizer, token_ids: Sequence[int]) -> list[tuple[int, int, str]]:
    """Map normalized words to token prefix boundaries, including intervening separators."""
    if not token_ids:
        return []
    spans: list[tuple[int, int, str]] = []
    prev_words: list[str] = []
    word_start = 0
    for idx in range(len(token_ids)):
        text = tokenizer.decode(list(token_ids[: idx + 1]), skip_special_tokens=True)
        words = normalize(text).split()
        if len(words) > len(prev_words):
            if prev_words:
                spans.append((word_start, idx, prev_words[-1]))
                word_start = idx
            for extra in words[len(prev_words) : -1]:
                spans.append((word_start, idx + 1, extra))
                word_start = idx + 1
            prev_words = words
        elif prev_words and words and words[-1] != prev_words[-1]:
            prev_words = words
    if prev_words:
        spans.append((word_start, len(token_ids), prev_words[-1]))
    return spans


def word_safe_token_prefix(
    tokenizer,
    token_ids: Sequence[int],
    max_tokens: int,
    *,
    allow_trailing_word: bool = False,
) -> int:
    """Largest token prefix length <= max_tokens ending on a confirmed word boundary.

    When allow_trailing_word=False (non-terminal open prefix without <EOS>), excludes
    spans[-1] so an incomplete BPE word (e.g. " month" before "s") is never locked.
    """
    if max_tokens <= 0 or not token_ids:
        return 0
    spans = token_word_boundaries(tokenizer, token_ids)
    usable = spans if allow_trailing_word else spans[:-1]
    safe = 0
    for _, tok_end, _ in usable:
        if tok_end <= max_tokens:
            safe = tok_end
        else:
            break
    return safe


@dataclass
class WordTrajectory:
    """Track displayed word stabilization times, erasures (NE), and retrospective edits."""

    words: tuple[str, ...] = ()
    stabilized_ms: list[int] = field(default_factory=list)
    total_emitted: int = 0
    total_erased: int = 0
    edit_events: list[dict] = field(default_factory=list)

    def update(self, new_words: Sequence[str], time_ms: int) -> None:
        new_t = tuple(new_words)
        old_t = self.words
        prefix_same = 0
        limit = min(len(old_t), len(new_t))
        while prefix_same < limit and old_t[prefix_same] == new_t[prefix_same]:
            prefix_same += 1
        erased_now = len(old_t) - prefix_same
        self.total_erased += erased_now
        self.total_emitted += len(new_t) - prefix_same

        if erased_now > 0:
            first_changed_idx = prefix_same
            words_back = len(old_t) - first_changed_idx
            age_ms = time_ms - self.stabilized_ms[first_changed_idx]
            self.edit_events.append(
                dict(
                    time_ms=int(time_ms),
                    first_changed_idx=int(first_changed_idx),
                    old_words=list(old_t),
                    new_words=list(new_t),
                    old_len=len(old_t),
                    new_len=len(new_t),
                    words_back=int(words_back),
                    age_ms=int(age_ms),
                    old_suffix=list(old_t[first_changed_idx:]),
                    new_suffix=list(new_t[first_changed_idx:]),
                )
            )

        new_stab = list(self.stabilized_ms[:prefix_same]) + [int(time_ms)] * (len(new_t) - prefix_same)
        self.words = new_t
        self.stabilized_ms = new_stab


@dataclass
class StreamingPolicyState:
    """State for one prefix-locked streaming policy on a single trial."""

    name: str
    kind: str  # unconstrained | append_only | la | tail_words | conf | alignatt
    param: float = 0.0
    committed_ids: tuple[int, ...] = ()
    committed_words: tuple[str, ...] = ()
    commit_times_ms: list[int] = field(default_factory=list)
    recent_hyps: list[tuple[int, ...]] = field(default_factory=list)
    traj: WordTrajectory = field(default_factory=WordTrajectory)
    events: list[dict] = field(default_factory=list)

    def step(
        self,
        tokenizer,
        hyp_ids: Sequence[int],
        hyp_logprobs: Sequence[float],
        time_ms: int,
        final: bool,
        *,
        ended: bool = True,
        attn_peaks_bins: Sequence[float] | None = None,
        attn_valid_mass: Sequence[float] | None = None,
        prefix_bins_scaled: float | None = None,
        spoken_words_so_far: int | None = None,
        no_speech_prob: float | None = None,
    ) -> None:
        ids = tuple(int(x) for x in hyp_ids)
        lps = tuple(float(x) for x in hyp_logprobs)
        if ids[: len(self.committed_ids)] != self.committed_ids:
            raise ValueError(f"{self.name}: decoder violated committed prefix")

        # Only lock trailing word on final chunk (never on non-final chunks, since a subsequent
        # chunk can append a BPE suffix token like "s"/"ing" after a previously committed word).
        closed = bool(final)
        display_ids = ids
        if not final and self.kind == "alignatt" and attn_peaks_bins is not None and prefix_bins_scaled is not None:
            # Stop before first uncommitted token whose alignment-head peak falls within
            # `param` ms of the arrived prefix edge OR puts <50% attention mass on valid frames.
            guard_bins = self.param / 20.0
            cutoff = len(ids)
            for idx in range(len(self.committed_ids), len(ids)):
                low_mass = (
                    attn_valid_mass is not None
                    and idx < len(attn_valid_mass)
                    and attn_valid_mass[idx] < 0.5
                )
                near_edge = (
                    idx < len(attn_peaks_bins)
                    and attn_peaks_bins[idx] >= max(0.0, prefix_bins_scaled - guard_bins)
                )
                if low_mass or near_edge:
                    cutoff = idx
                    break
            safe_cut = max(
                len(self.committed_ids),
                word_safe_token_prefix(tokenizer, ids, cutoff, allow_trailing_word=(closed and cutoff == len(ids))),
            )
            display_ids = ids[:safe_cut]

        # For append_only, never display an unclosed trailing word that isn't committed yet.
        if not final and self.kind == "append_only":
            safe_disp = max(
                len(self.committed_ids),
                word_safe_token_prefix(tokenizer, ids, len(ids), allow_trailing_word=closed),
            )
            display_ids = ids[:safe_disp]

        display_text = tokenizer.decode(list(display_ids), skip_special_tokens=True)
        display_words = normalize(display_text).split()
        self.traj.update(display_words, time_ms)

        new_commit_len = len(self.committed_ids)
        if final:
            new_commit_len = len(ids)
        elif self.kind == "unconstrained":
            new_commit_len = 0
        elif self.kind == "append_only":
            new_commit_len = max(
                new_commit_len,
                word_safe_token_prefix(tokenizer, ids, len(ids), allow_trailing_word=closed),
            )
        elif self.kind == "la":
            k = max(2, int(self.param))
            self.recent_hyps.append(ids)
            if len(self.recent_hyps) > k:
                self.recent_hyps.pop(0)
            if len(self.recent_hyps) >= k:
                lcp = len(self.recent_hyps[0])
                for prev in self.recent_hyps[1:]:
                    lcp = min(lcp, lcp_length(self.recent_hyps[0], prev))
                new_commit_len = max(
                    new_commit_len,
                    word_safe_token_prefix(tokenizer, ids, lcp, allow_trailing_word=(closed and lcp == len(ids))),
                )
        elif self.kind == "tail_words":
            w_keep = max(0, int(self.param))
            spans = token_word_boundaries(tokenizer, ids)
            usable = spans if closed else spans[:-1]
            lock_words = max(0, len(usable) - w_keep)
            if lock_words > 0:
                new_commit_len = max(new_commit_len, usable[lock_words - 1][1])
        elif self.kind == "conf":
            thresh = float(self.param)
            spans = token_word_boundaries(tokenizer, ids)
            usable = spans if closed else spans[:-1]
            for tok_start, tok_end, _ in usable:
                if tok_end <= new_commit_len:
                    continue
                word_lps = lps[tok_start:tok_end]
                if word_lps and min(math.exp(lp) for lp in word_lps) >= thresh:
                    new_commit_len = tok_end
                else:
                    break
        elif self.kind == "alignatt":
            new_commit_len = max(new_commit_len, len(display_ids))
        else:
            raise ValueError(f"Unknown policy kind: {self.kind}")

        new_commit_len = max(len(self.committed_ids), min(new_commit_len, len(ids)))
        self.committed_ids = ids[:new_commit_len]
        commit_text = tokenizer.decode(list(self.committed_ids), skip_special_tokens=True)
        new_commit_words = tuple(normalize(commit_text).split())
        if len(new_commit_words) > len(self.committed_words):
            self.commit_times_ms.extend([int(time_ms)] * (len(new_commit_words) - len(self.committed_words)))
            self.committed_words = new_commit_words
        elif new_commit_words != self.committed_words:
            # Rare normalization merge/mutation; keep timestamps aligned.
            self.committed_words = new_commit_words
            self.commit_times_ms = self.commit_times_ms[: len(new_commit_words)]

        extra_words = None
        if not final and spoken_words_so_far is not None:
            extra_words = max(0, len(display_words) - int(spoken_words_so_far))

        self.events.append(
            dict(
                time_ms=int(time_ms),
                final=bool(final),
                ended=bool(ended),
                no_speech_prob=float(no_speech_prob) if no_speech_prob is not None else None,
                n_display_words=len(display_words),
                n_committed_words=len(self.committed_words),
                spoken_words_so_far=spoken_words_so_far,
                extra_words=extra_words,
                display_text=display_text,
                commit_text=commit_text,
            )
        )


def default_policies() -> dict[str, StreamingPolicyState]:
    return {
        "unconstrained": StreamingPolicyState("unconstrained", "unconstrained"),
        "append_only": StreamingPolicyState("append_only", "append_only"),
        "la2": StreamingPolicyState("la2", "la", param=2),
        "la3": StreamingPolicyState("la3", "la", param=3),
        "tail_w2": StreamingPolicyState("tail_w2", "tail_words", param=2),
        "tail_w4": StreamingPolicyState("tail_w4", "tail_words", param=4),
        "conf_085": StreamingPolicyState("conf_085", "conf", param=0.85),
        "alignatt_600": StreamingPolicyState("alignatt_600", "alignatt", param=600.0),
    }


def compute_speech_span_laal_ms(
    emission_ms: Sequence[int],
    ref_len: int,
    speech_start_ms: float,
    speech_end_ms: float,
) -> float | None:
    """Speech-span LAAL (Papi et al., 2022) measured over [speech_start_ms, speech_end_ms]."""
    span = float(speech_end_ms - speech_start_ms)
    if not emission_ms or ref_len <= 0 or span <= 0:
        return None
    gamma = max(len(emission_ms), ref_len) / span
    lags = []
    for i, d_t in enumerate(emission_ms, start=1):
        ideal = speech_start_ms + (i - 1) / gamma
        lags.append(float(d_t) - ideal)
        if d_t >= speech_end_ms:
            break
    return float(sum(lags) / len(lags)) if lags else None


def _error_slots(ref: str, hyp: str) -> list[int]:
    words = normalize(ref).split()
    decoded = normalize(hyp).split()
    slots = [0] * (2 * len(words) + 1)
    gap = 0
    for i, j in aligned_indices(words, decoded):
        if i is None:
            slots[2 * gap] += 1
        else:
            slots[2 * i + 1] = int(j is None or words[i] != decoded[j])
            gap = i + 1
    return slots


def score_trial(
    trial_id: int,
    day: int,
    ref: str,
    trial_duration_ms: int,
    word_intervals_ms: Sequence[tuple[int, int]] | None,
    state: StreamingPolicyState,
    append_only_text: str | None,
) -> dict:
    """Compute trial-level accuracy, NE, stratified aligned UPL, speech-span LAAL, and prefix-ED edits."""
    ref_words = normalize(ref).split()
    final_text = state.events[-1]["display_text"] if state.events else ""
    final_words = normalize(final_text).split()
    pre_flush_commit_text = state.events[-2]["commit_text"] if len(state.events) >= 2 else ""
    pre_flush_commit_words = normalize(pre_flush_commit_text).split()

    final_slots = _error_slots(ref, final_text)
    append_slots = _error_slots(ref, append_only_text) if append_only_text is not None else None
    deltas = ([a - b for a, b in zip(append_slots, final_slots, strict=True)]
              if append_slots is not None else None)
    ce, ref_chars = char_errors(ref, final_text)
    trial_wer = sum(final_slots) / len(ref_words) if ref_words else 0.0

    # Pre-flush committed-word error rate using streaming prefix edit distance (indel-invariant).
    commit_prefix_ed = prefix_edit_distance(ref_words, pre_flush_commit_words) if pre_flush_commit_words else 0

    # Stratified aligned UPL on correctly matched words (non-final vs utterance-final).
    stab_upl_nonfinal: list[float] = []
    stab_upl_final: list[float] = []
    comm_upl_nonfinal: list[float] = []
    comm_upl_final: list[float] = []
    premature_stab = 0
    premature_comm = 0
    matched_words = 0
    if word_intervals_ms is not None and len(word_intervals_ms) == len(ref_words):
        last_ref_idx = len(ref_words) - 1
        for i, j in aligned_indices(ref_words, final_words):
            if i is not None and j is not None and ref_words[i] == final_words[j]:
                matched_words += 1
                w_end = float(word_intervals_ms[i][1])
                is_last = i == last_ref_idx
                if j < len(state.traj.stabilized_ms):
                    lag_s = float(state.traj.stabilized_ms[j]) - w_end
                    (stab_upl_final if is_last else stab_upl_nonfinal).append(lag_s)
                    if lag_s < 0:
                        premature_stab += 1
                if j < len(state.commit_times_ms):
                    lag_c = float(state.commit_times_ms[j]) - w_end
                    (comm_upl_final if is_last else comm_upl_nonfinal).append(lag_c)
                    if lag_c < 0:
                        premature_comm += 1

    # Partial-prefix over-generation & no_speech_prob separation (pre-speech vs in-speech).
    nonterminal_events = [e for e in state.events if not e["final"] and e["extra_words"] is not None]
    overgen_chunks = sum(1 for e in nonterminal_events if e["extra_words"] > 0)
    overgen_total_extra = sum(e["extra_words"] for e in nonterminal_events)
    pre_speech_events = [e for e in nonterminal_events if e["spoken_words_so_far"] == 0]
    pre_speech_nonempty = sum(1 for e in pre_speech_events if e["n_display_words"] > 0)

    # Retrospective edit-horizon stats using length-matched streaming prefix edit distance
    # (never gives retrospective edits credit for newly appended words!).
    edit_words_back = [e["words_back"] for e in state.traj.edit_events]
    edit_ages_ms = [e["age_ms"] for e in state.traj.edit_events]
    edits_helped = 0
    edits_hurt = 0
    edits_neutral = 0
    for ev in state.traj.edit_events:
        old_w = ev["old_words"]
        new_w = ev["new_words"]
        # Compare old_w against the length-matched revised span (isolates retrospective edit from appends).
        cmp_new = new_w[: min(len(new_w), len(old_w))]
        err_before = prefix_edit_distance(ref_words, old_w)
        err_after = prefix_edit_distance(ref_words, cmp_new)
        if err_after < err_before:
            edits_helped += 1
        elif err_after > err_before:
            edits_hurt += 1
        else:
            edits_neutral += 1

    sp_start = float(word_intervals_ms[0][0]) if word_intervals_ms else 0.0
    sp_end = float(word_intervals_ms[-1][1]) if word_intervals_ms else float(trial_duration_ms)

    return dict(
        trial_id=int(trial_id),
        day=int(day),
        ref=ref,
        hyp=final_text,
        duration_ms=int(trial_duration_ms),
        ref_words=len(ref_words),
        hyp_words=len(final_words),
        word_edits=int(sum(final_slots)),
        trial_wer=float(trial_wer),
        capped_trial_wer=float(min(trial_wer, 1.0)),
        catastrophic=bool(trial_wer >= 1.0),
        append_word_edits=sum(append_slots) if append_slots is not None else None,
        rescues_vs_append=sum(max(0, d) for d in deltas) if deltas is not None else None,
        regressions_vs_append=sum(max(0, -d) for d in deltas) if deltas is not None else None,
        char_edits=int(ce),
        ref_chars=int(ref_chars),
        pre_flush_committed_words=len(pre_flush_commit_words),
        commit_prefix_ed=int(commit_prefix_ed),
        total_emitted_words=int(state.traj.total_emitted),
        total_erased_words=int(state.traj.total_erased),
        n_edit_events=len(state.traj.edit_events),
        edits_helped=int(edits_helped),
        edits_hurt=int(edits_hurt),
        edits_neutral=int(edits_neutral),
        edit_words_back=edit_words_back,
        edit_ages_ms=edit_ages_ms,
        matched_words=int(matched_words),
        stab_upl_nonfinal_ms=stab_upl_nonfinal,
        stab_upl_final_ms=stab_upl_final,
        comm_upl_nonfinal_ms=comm_upl_nonfinal,
        comm_upl_final_ms=comm_upl_final,
        premature_stab=int(premature_stab),
        premature_comm=int(premature_comm),
        laal_stab_ms=compute_speech_span_laal_ms(state.traj.stabilized_ms, len(ref_words), sp_start, sp_end),
        laal_comm_ms=compute_speech_span_laal_ms(state.commit_times_ms, len(ref_words), sp_start, sp_end),
        nonterminal_chunks=len(nonterminal_events),
        overgen_chunks=int(overgen_chunks),
        overgen_total_extra=int(overgen_total_extra),
        pre_speech_chunks=len(pre_speech_events),
        pre_speech_nonempty_chunks=int(pre_speech_nonempty),
    )


def _quantiles(values: Sequence[float]) -> dict:
    if not values:
        return dict(n=0, mean=None, p50=None, p90=None)
    arr = np.asarray(values, dtype=np.float64)
    return dict(
        n=int(arr.size),
        mean=float(arr.mean()),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
    )


def aggregate_scores(
    rows: Sequence[dict],
    *,
    mic_lead_ms: float | None = NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
) -> dict:
    ref_words = sum(r["ref_words"] for r in rows)
    hyp_words = sum(r["hyp_words"] for r in rows)
    word_edits = sum(r["word_edits"] for r in rows)
    has_append = bool(rows) and all(r["append_word_edits"] is not None for r in rows)
    append_edits = sum(r["append_word_edits"] for r in rows) if has_append else None
    ref_chars = sum(r["ref_chars"] for r in rows)
    char_edits = sum(r["char_edits"] for r in rows)
    erased = sum(r["total_erased_words"] for r in rows)
    emitted = sum(r["total_emitted_words"] for r in rows)
    commit_ed = sum(r["commit_prefix_ed"] for r in rows)
    pre_flush_words = sum(r["pre_flush_committed_words"] for r in rows)

    stab_nf = [x for r in rows for x in r["stab_upl_nonfinal_ms"]]
    stab_fn = [x for r in rows for x in r["stab_upl_final_ms"]]
    stab_all = stab_nf + stab_fn
    comm_nf = [x for r in rows for x in r["comm_upl_nonfinal_ms"]]
    comm_fn = [x for r in rows for x in r["comm_upl_final_ms"]]
    comm_all = comm_nf + comm_fn

    laal_s = [r["laal_stab_ms"] for r in rows if r["laal_stab_ms"] is not None]
    laal_c = [r["laal_comm_ms"] for r in rows if r["laal_comm_ms"] is not None]

    matched = sum(r["matched_words"] for r in rows)
    prem_s = sum(r["premature_stab"] for r in rows)
    prem_c = sum(r["premature_comm"] for r in rows)

    nt_chunks = sum(r["nonterminal_chunks"] for r in rows)
    overgen_chunks = sum(r["overgen_chunks"] for r in rows)
    overgen_extra = sum(r["overgen_total_extra"] for r in rows)
    pre_chunks = sum(r["pre_speech_chunks"] for r in rows)
    pre_nonempty = sum(r["pre_speech_nonempty_chunks"] for r in rows)

    edit_wb = [x for r in rows for x in r["edit_words_back"]]
    edit_age = [x for r in rows for x in r["edit_ages_ms"]]
    helped = sum(r["edits_helped"] for r in rows)
    hurt = sum(r["edits_hurt"] for r in rows)
    neutral = sum(r["edits_neutral"] for r in rows)

    return dict(
        n_trials=len(rows),
        ref_words=int(ref_words),
        wer=word_edits / ref_words if ref_words else None,
        capped_wer_mean=float(np.mean([r["capped_trial_wer"] for r in rows])) if rows else None,
        catastrophic_trial_rate=sum(1 for r in rows if r["catastrophic"]) / len(rows) if rows else None,
        cer=char_edits / ref_chars if ref_chars else None,
        append_only_wer=append_edits / ref_words if has_append and ref_words else None,
        net_gain_vs_append_pp=100.0 * (append_edits - word_edits) / ref_words if has_append and ref_words else None,
        rescues_vs_append=sum(r["rescues_vs_append"] for r in rows) if has_append else None,
        regressions_vs_append=sum(r["regressions_vs_append"] for r in rows) if has_append else None,
        pre_flush_commit_frac=pre_flush_words / ref_words if ref_words else None,
        pre_flush_commit_prefix_wer=commit_ed / pre_flush_words if pre_flush_words else None,
        normalized_erasure_ref=erased / ref_words if ref_words else None,
        normalized_erasure_hyp=erased / hyp_words if hyp_words else None,
        word_revision_rate=erased / emitted if emitted else None,
        n_edit_events=int(sum(r["n_edit_events"] for r in rows)),
        edits_helped=int(helped),
        edits_hurt=int(hurt),
        edits_neutral=int(neutral),
        edit_help_rate=helped / (helped + hurt) if (helped + hurt) else None,
        edit_words_back=_quantiles(edit_wb),
        edit_age_ms=_quantiles(edit_age),
        edit_within_2_words_frac=sum(1 for x in edit_wb if x <= 2) / len(edit_wb) if edit_wb else None,
        edit_within_4_words_frac=sum(1 for x in edit_wb if x <= 4) / len(edit_wb) if edit_wb else None,
        stabilized_upl_neural_all_ms=_quantiles(stab_all),
        stabilized_upl_neural_nonfinal_ms=_quantiles(stab_nf),
        stabilized_upl_neural_final_ms=_quantiles(stab_fn),
        stabilized_upl_mic_cal_nonfinal_ms=(
            _quantiles([x - float(mic_lead_ms) for x in stab_nf]) if mic_lead_ms is not None else None
        ),
        commit_upl_neural_all_ms=_quantiles(comm_all),
        commit_upl_neural_nonfinal_ms=_quantiles(comm_nf),
        commit_upl_neural_final_ms=_quantiles(comm_fn),
        commit_upl_mic_cal_nonfinal_ms=(
            _quantiles([x - float(mic_lead_ms) for x in comm_nf]) if mic_lead_ms is not None else None
        ),
        mic_lead_ms_used=float(mic_lead_ms) if mic_lead_ms is not None else None,
        premature_stab_rate=prem_s / matched if matched else None,
        premature_comm_rate=prem_c / matched if matched else None,
        laal_stab_speech_span_ms=_quantiles(laal_s),
        laal_comm_speech_span_ms=_quantiles(laal_c),
        overgen_chunk_rate=overgen_chunks / nt_chunks if nt_chunks else None,
        mean_extra_words_per_chunk=overgen_extra / nt_chunks if nt_chunks else None,
        pre_speech_hallucination_rate=pre_nonempty / pre_chunks if pre_chunks else None,
    )


@torch.no_grad()
def greedy_from_encoder(
    model,
    encoder_outputs,
    prompt: Sequence[int],
    committed_batch: Sequence[Sequence[int]],
    max_tokens: int,
    *,
    allow_empty_start: bool = False,
    return_attn_peaks: bool = False,
    valid_frames_scaled: Sequence[int] | None = None,
) -> tuple[list[list[int]], list[list[float]], list[bool], list[float], list[list[float]] | None, list[list[float]] | None]:
    """Batched greedy Whisper decode from cached encoder_outputs + committed prefix.

    Returns (tokens, logprobs, ended, no_speech_probs, attn_peaks_bins, attn_valid_mass).
    Uses Whisper's canonical alignment_heads with PRE-SOFTMAX masking of future zero-pad frames.
    """
    device = encoder_outputs.last_hidden_state.device
    cfg = model.whisper.generation_config
    eos = model.whisper.config.eos_token_id
    max_pos = model.whisper.config.max_target_positions
    batch_size = len(committed_batch)

    raw_heads = getattr(cfg, "alignment_heads", None)
    align_heads = [tuple(h) for h in raw_heads] if raw_heads else list(DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS)
    align_layer_idxs = sorted({l for l, _ in align_heads})
    heads_by_layer: dict[int, list[int]] = {}
    for l_idx, h_idx in align_heads:
        heads_by_layer.setdefault(l_idx, []).append(h_idx)

    groups: dict[int, list[int]] = {}
    for i, c in enumerate(committed_batch):
        groups.setdefault(len(c), []).append(i)

    out_tokens: list[list[int]] = [[] for _ in range(batch_size)]
    out_lps: list[list[float]] = [[] for _ in range(batch_size)]
    out_ended: list[bool] = [False for _ in range(batch_size)]
    out_no_speech: list[float] = [0.0 for _ in range(batch_size)]
    out_peaks: list[list[float]] | None = [[] for _ in range(batch_size)] if return_attn_peaks else None
    out_mass: list[list[float]] | None = [[] for _ in range(batch_size)] if return_attn_peaks else None

    decoder = model.whisper.model.decoder
    captured_q: dict[int, torch.Tensor] = {}

    def _make_hook(layer_idx: int):
        def _hook(_mod, args, kwargs, _out):
            h = args[0] if args else kwargs["hidden_states"]
            captured_q[layer_idx] = h.detach()
        return _hook

    hooks = []
    enc_k_proj: dict[int, torch.Tensor] = {}
    if return_attn_peaks:
        for l_idx in align_layer_idxs:
            layer = decoder.layers[l_idx]
            hooks.append(layer.encoder_attn.register_forward_hook(_make_hook(l_idx), with_kwargs=True))
            enc_k_proj[l_idx] = layer.encoder_attn.k_proj(encoder_outputs.last_hidden_state).detach()

    # Build begin_suppress set (removing eos if allow_empty_start=True).
    begin_suppress = list(cfg.begin_suppress_tokens or [])
    if allow_empty_start:
        begin_suppress = [t for t in begin_suppress if t != eos]

    try:
        for c_len, idxs in groups.items():
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            sub_enc = type(encoder_outputs)(last_hidden_state=encoder_outputs.last_hidden_state.index_select(0, idx_t))
            prefix_rows = [list(prompt) + list(committed_batch[i]) for i in idxs]
            ids = torch.tensor(prefix_rows, device=device, dtype=torch.long)
            finished = torch.zeros(len(idxs), dtype=torch.bool, device=device)
            steps, scores, peaks_steps, mass_steps = [], [], [], []
            step0_ns = [0.0] * len(idxs)
            cache = None
            max_new = min(max_tokens - c_len, max_pos - ids.shape[1] + 1)
            sub_k = {l_idx: k.index_select(0, idx_t) for l_idx, k in enc_k_proj.items()} if return_attn_peaks else {}

            for step in range(max(0, max_new)):
                captured_q.clear()
                out = model.whisper(
                    encoder_outputs=sub_enc,
                    decoder_input_ids=ids,
                    past_key_values=cache,
                    use_cache=True,
                )
                raw_logits = out.logits[:, -1].float()
                if step == 0:
                    # Native Whisper measures P(<|nocaptions|>) right after <|startoftranscript|> (prompt[0]),
                    # not after <|notimestamps|>; fall back to last prompt token if prompt length is 1.
                    sot_pos = 0 if (c_len == 0 and out.logits.shape[1] >= 1) else -1
                    sot_probs = out.logits[:, sot_pos].float().softmax(-1)
                    if WHISPER_NO_SPEECH_ID < sot_probs.shape[-1]:
                        step0_ns = sot_probs[:, WHISPER_NO_SPEECH_ID].tolist()

                logits = raw_logits.clone()
                lp = raw_logits.log_softmax(-1)
                if allow_empty_start and step == 0 and c_len == 0:
                    # Keep eos (50256) and <|nocaptions|> (50361) unmasked at step 0,
                    # even though Base.en's default suppress_tokens includes 50361.
                    mask_high = torch.ones(logits.shape[-1], dtype=torch.bool, device=device)
                    mask_high[: eos + 1] = False
                    if WHISPER_NO_SPEECH_ID < logits.shape[-1]:
                        mask_high[WHISPER_NO_SPEECH_ID] = False
                    logits[:, mask_high] = -torch.inf
                    sup = [t for t in (cfg.suppress_tokens or []) if t != WHISPER_NO_SPEECH_ID]
                    logits[:, sup] = -torch.inf
                    logits[:, begin_suppress] = -torch.inf
                else:
                    logits[:, eos + 1 :] = -torch.inf
                    logits[:, cfg.suppress_tokens or []] = -torch.inf
                    if step == 0 and c_len == 0:
                        logits[:, begin_suppress] = -torch.inf

                next_ids = logits.argmax(-1, keepdim=True)
                # Map <|nocaptions|> at step 0 cleanly to immediate EOS (empty hypothesis).
                if allow_empty_start and step == 0 and c_len == 0:
                    next_ids = torch.where(next_ids == WHISPER_NO_SPEECH_ID, torch.full_like(next_ids, eos), next_ids)

                steps.append(next_ids[:, 0])
                scores.append(lp.gather(1, next_ids)[:, 0])

                if return_attn_peaks and captured_q:
                    # Average raw attention scores over canonical alignment heads, compute valid mass
                    # over full 1500 frames, AND compute pre-softmax masked peak over [0, vf).
                    full_prob_sum = None
                    raw_score_sum = None
                    n_selected_heads = 0
                    for l_idx in align_layer_idxs:
                        ea = decoder.layers[l_idx].encoder_attn
                        q = ea.q_proj(captured_q[l_idx][:, -1:, :]) * ea.scaling
                        bsz, _, dim = q.shape
                        n_heads = ea.num_heads
                        hdim = dim // n_heads
                        qh = q.view(bsz, 1, n_heads, hdim).transpose(1, 2)
                        kh = sub_k[l_idx].view(bsz, -1, n_heads, hdim).transpose(1, 2)
                        sel = torch.tensor(heads_by_layer[l_idx], device=device, dtype=torch.long)
                        qh_sel = qh.index_select(1, sel)
                        kh_sel = kh.index_select(1, sel)
                        sc = torch.matmul(qh_sel, kh_sel.transpose(-2, -1)).float().squeeze(2)  # [B, H_sel, 1500]
                        pr = sc.softmax(dim=-1)
                        full_prob_sum = pr.sum(dim=1) if full_prob_sum is None else full_prob_sum + pr.sum(dim=1)
                        raw_score_sum = sc.sum(dim=1) if raw_score_sum is None else raw_score_sum + sc.sum(dim=1)
                        n_selected_heads += len(heads_by_layer[l_idx])
                    full_prob_mean = full_prob_sum / max(1, n_selected_heads)
                    raw_score_mean = raw_score_sum / max(1, n_selected_heads)

                    step_peaks, step_mass = [], []
                    for bi, orig_i in enumerate(idxs):
                        vf = int(valid_frames_scaled[orig_i]) if valid_frames_scaled is not None else raw_score_mean.shape[-1]
                        vf = max(1, min(vf, raw_score_mean.shape[-1]))
                        valid_mass = float(full_prob_mean[bi, :vf].sum().item())
                        # Pre-softmax masking on valid frames only.
                        w_masked = raw_score_mean[bi, :vf].softmax(dim=-1)
                        step_peaks.append(float(w_masked.argmax().item()))
                        step_mass.append(valid_mass)
                    peaks_steps.append(step_peaks)
                    mass_steps.append(step_mass)

                finished |= next_ids[:, 0].eq(eos)
                if finished.all():
                    break
                ids = next_ids
                cache = out.past_key_values

            gen_toks = torch.stack(steps, 1).tolist() if steps else [[] for _ in idxs]
            gen_lps = torch.stack(scores, 1).tolist() if scores else [[] for _ in idxs]
            for bi, orig_i in enumerate(idxs):
                row_t = gen_toks[bi]
                row_lp = gen_lps[bi]
                did_end = eos in row_t
                n = row_t.index(eos) if did_end else len(row_t)
                comm = list(committed_batch[orig_i])
                out_tokens[orig_i] = comm + row_t[:n]
                out_lps[orig_i] = [0.0] * len(comm) + row_lp[:n]
                out_ended[orig_i] = bool(did_end)
                out_no_speech[orig_i] = float(step0_ns[bi])
                if out_peaks is not None and out_mass is not None:
                    out_peaks[orig_i] = [0.0] * len(comm) + [peaks_steps[s][bi] for s in range(n)]
                    out_mass[orig_i] = [1.0] * len(comm) + [mass_steps[s][bi] for s in range(n)]
    finally:
        for h in hooks:
            h.remove()

    return out_tokens, out_lps, out_ended, out_no_speech, out_peaks, out_mass

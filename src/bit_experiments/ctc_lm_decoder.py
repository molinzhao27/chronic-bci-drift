"""Open-vocabulary word-boundary LM-guided CTC Prefix Beam Search (zero closed-vocab lexicon).

Designed for character-level CTC models (vocab: 0=<blank>, 1=' ', 2..27=a..z):
  - Exact Graves/Hannun prefix beam search with fast high-blank frame folding (preserves repeated letters).
  - Space-triggered batched contextual causal LM scoring (e.g., Qwen/Qwen2.5-0.5B in bf16):
      score(p) = log(p_b + p_nb) + alpha * log P_LM(completed_words(p)) + beta * n_completed_words(p)
  - Returns top-1 hypothesis plus per-trial confidence metrics (beam posterior mass, LM NLL/word,
    and acoustic log-prob/char) for zero-label LM-guided pseudo-labeling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from bit_experiments.subword_ctc import BLANK_ID, CharTokenizer

NEG_INF = -1e30


def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


class LMScorer(Protocol):
    """Protocol for batched causal LM log-probability scoring."""

    def score_batch(self, texts: Sequence[str]) -> list[float]:
        """Return total natural-log probability log P_LM(text) for each text in `texts`."""
        ...


class CausalLMScorer:
    """Batched HuggingFace AutoModelForCausalLM scorer with BOS/EOS prefix so the first word is scored."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        device: str | torch.device = "cuda",
        *,
        batch_size: int = 48,
        dtype: torch.dtype | None = None,
        max_cache_size: int = 50_000,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if "instruct" in model_name.lower() or "chat" in model_name.lower():
            raise ValueError(f"Use a base causal LM (not instruct/chat) for log P(y) scoring: got {model_name!r}")

        self.model_name = model_name
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.max_cache_size = int(max_cache_size)
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.bos_id = (
            self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        )
        if self.bos_id is None:
            raise ValueError(f"Tokenizer for {model_name} has neither bos_token_id nor eos_token_id")

        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._cache: dict[str, float] = {"": 0.0}

    def clear_cache(self) -> None:
        self._cache = {"": 0.0}

    @torch.no_grad()
    def score_batch(self, texts: Sequence[str]) -> list[float]:
        """Return natural log-prob log P_LM(text) for each string, using a bounded dict cache."""
        if len(self._cache) > self.max_cache_size:
            self.clear_cache()

        missing: list[str] = []
        seen_missing: set[str] = set()
        for t in texts:
            if t not in self._cache and t not in seen_missing:
                missing.append(t)
                seen_missing.add(t)

        if missing:
            # Encode all missing texts with leading BOS/EOS so token 0 is scored
            enc_list = []
            for t in missing:
                ids = self.tok.encode(t, add_special_tokens=False)
                enc_list.append([self.bos_id] + ids)

            # Sort by length (with text tie-breaker for determinism) to minimize padding waste
            order = sorted(range(len(missing)), key=lambda i: (len(enc_list[i]), missing[i]))
            pad_id = int(self.tok.pad_token_id)

            for start in range(0, len(order), self.batch_size):
                chunk_idx = order[start : start + self.batch_size]
                seqs = [enc_list[i] for i in chunk_idx]
                max_len = max(len(s) for s in seqs)
                if max_len < 2:
                    for i in chunk_idx:
                        self._cache[missing[i]] = 0.0
                    continue

                inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
                for row, s in enumerate(seqs):
                    inp[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                    attn[row, : len(s)] = 1

                logits = self.model(input_ids=inp, attention_mask=attn).logits.float()
                log_p = F.log_softmax(logits[:, :-1, :], dim=-1)
                targets = inp[:, 1:]
                tok_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                mask = attn[:, 1:].float()
                seq_lp = (tok_lp * mask).sum(dim=1).cpu().tolist()
                for i, val in zip(chunk_idx, seq_lp):
                    self._cache[missing[i]] = float(val)

        return [self._cache[t] for t in texts]


@dataclass
class BeamResult:
    text: str
    total_score: float
    ctc_score: float
    lm_score: float
    beam_posterior: float
    lm_nll_per_word: float
    n_words: int
    top_beams: list[tuple[str, float]]


def _completed_word_prefix(prefix: str) -> str:
    """Return the completed-word substring of `prefix` (everything before the in-progress partial word)."""
    p = prefix.lstrip(" ")
    if not p:
        return ""
    if p.endswith(" "):
        return p.rstrip(" ")
    idx = p.rfind(" ")
    return p[:idx] if idx >= 0 else ""


def _beam_total_score(
    prefix: str,
    pb: float,
    pnb: float,
    lm_val: float,
    alpha: float,
    beta: float,
    *,
    final: bool = False,
) -> float:
    ctc = _logaddexp(pb, pnb)
    if final:
        clean = prefix.strip()
        n_words = len(clean.split()) if clean else 0
    else:
        comp = _completed_word_prefix(prefix)
        n_words = len(comp.split()) if comp else 0
    return ctc + alpha * lm_val + beta * n_words


def ctc_prefix_beam_search_batch(
    log_probs_list: Sequence[np.ndarray],
    tok: CharTokenizer,
    lm_scorer: LMScorer | None = None,
    *,
    beam_width: int = 24,
    alpha: float = 0.8,
    beta: float = 0.5,
    top_k_chars: int = 6,
    blank_skip_prob: float = 0.995,
    char_prune_gap: float = 6.0,
) -> list[BeamResult]:
    """Run lockstep batched CTC prefix beam search with word-boundary causal LM scoring.

    Processing trials in lockstep lets all newly completed words at frame `t` across the whole
    batch share ONE single GPU forward pass of `lm_scorer`.
    """
    n_trials = len(log_probs_list)
    if n_trials == 0:
        return []

    id_to_ch = tok.id_to_piece
    blank_skip_lp = math.log(blank_skip_prob) if blank_skip_prob < 1.0 else 0.0
    use_lm = lm_scorer is not None and alpha > 0.0

    # Per-trial beams: dict[prefix_str -> (pb, pnb)]
    beams_per_trial: list[dict[str, tuple[float, float]]] = [{"": (0.0, NEG_INF)} for _ in range(n_trials)]
    # Local prefix -> lm_score cache
    lm_vals: dict[str, float] = {"": 0.0}

    lengths = [lp.shape[0] for lp in log_probs_list]
    max_t = max(lengths) if lengths else 0

    for t in range(max_t):
        pending_lm: set[str] = set()
        next_per_trial: list[dict[str, tuple[float, float]] | None] = [None] * n_trials

        for i in range(n_trials):
            if t >= lengths[i]:
                continue
            frame = log_probs_list[i][t]
            lp_blank = float(frame[BLANK_ID])
            cur_beams = beams_per_trial[i]

            # Exact fast path for ultra-high-blank frames: collapse p_nb into p_b
            # (crucial for preserving repeated characters like "ll" in "hello"!)
            if lp_blank >= blank_skip_lp:
                nxt_fast: dict[str, tuple[float, float]] = {}
                for p, (pb, pnb) in cur_beams.items():
                    nxt_fast[p] = (_logaddexp(pb, pnb) + lp_blank, NEG_INF)
                beams_per_trial[i] = nxt_fast
                continue

            # Select top-K non-blank character candidates
            nb_lp = frame[1:]
            k = min(top_k_chars, nb_lp.shape[0])
            top_idx = np.argpartition(nb_lp, -k)[-k:]
            max_nb = float(nb_lp[top_idx].max())
            cand_chars = [
                (int(idx) + 1, id_to_ch[int(idx) + 1], float(nb_lp[idx]))
                for idx in top_idx
                if float(nb_lp[idx]) >= max_nb - char_prune_gap
            ]

            nxt: dict[str, list[float]] = {}
            for p, (pb, pnb) in cur_beams.items():
                p_tot = _logaddexp(pb, pnb)
                # 1. Emit blank
                entry = nxt.get(p)
                if entry is None:
                    nxt[p] = [p_tot + lp_blank, NEG_INF]
                else:
                    entry[0] = _logaddexp(entry[0], p_tot + lp_blank)

                last_ch = p[-1] if p else ""
                # 2. Emit non-blank characters
                for _cid, ch, lp_c in cand_chars:
                    if ch == " " and (not p or last_ch == " "):
                        # Keep repeated-space & leading-space CTC mass on `p` (collapses to identical cleaned text)
                        entry_sp = nxt.get(p)
                        if entry_sp is None:
                            nxt[p] = [NEG_INF, p_tot + lp_c]
                        else:
                            entry_sp[1] = _logaddexp(entry_sp[1], p_tot + lp_c)
                        continue
                    if ch == last_ch:
                        # Repeat without blank -> stays on p
                        entry_same = nxt.get(p)
                        if entry_same is None:
                            nxt[p] = [NEG_INF, pnb + lp_c]
                        else:
                            entry_same[1] = _logaddexp(entry_same[1], pnb + lp_c)
                        # Repeat after blank -> extends to p + ch (space already handled above)
                        if pb > NEG_INF * 0.5:
                            p_ext = p + ch
                            entry_ext = nxt.get(p_ext)
                            if entry_ext is None:
                                nxt[p_ext] = [NEG_INF, pb + lp_c]
                            else:
                                entry_ext[1] = _logaddexp(entry_ext[1], pb + lp_c)
                    else:
                        p_ext = p + ch
                        entry_ext = nxt.get(p_ext)
                        if entry_ext is None:
                            nxt[p_ext] = [NEG_INF, p_tot + lp_c]
                        else:
                            entry_ext[1] = _logaddexp(entry_ext[1], p_tot + lp_c)

            # Pre-prune aggressively on acoustic score + existing LM score if huge, then score new word boundaries
            nxt_tuples = {p: (v[0], v[1]) for p, v in nxt.items()}
            if len(nxt_tuples) > beam_width * 4:
                scored_pre = sorted(
                    nxt_tuples.items(),
                    key=lambda kv: _logaddexp(kv[1][0], kv[1][1])
                    + (alpha * lm_vals.get(_completed_word_prefix(kv[0]), 0.0) if use_lm else 0.0),
                    reverse=True,
                )[: beam_width * 4]
                nxt_tuples = dict(scored_pre)

            next_per_trial[i] = nxt_tuples
            if use_lm:
                for p in nxt_tuples:
                    comp = _completed_word_prefix(p)
                    if comp and comp not in lm_vals:
                        pending_lm.add(comp)

        if use_lm and pending_lm:
            pending_list = sorted(pending_lm)
            scores = lm_scorer.score_batch(pending_list)  # type: ignore[union-attr]
            for txt, sc in zip(pending_list, scores):
                lm_vals[txt] = sc

        for i in range(n_trials):
            nxt_t = next_per_trial[i]
            if nxt_t is None:
                continue
            ranked = sorted(
                nxt_t.items(),
                key=lambda kv: _beam_total_score(
                    kv[0],
                    kv[1][0],
                    kv[1][1],
                    lm_vals.get(_completed_word_prefix(kv[0]), 0.0) if use_lm else 0.0,
                    alpha if use_lm else 0.0,
                    beta,
                    final=False,
                ),
                reverse=True,
            )[:beam_width]
            beams_per_trial[i] = dict(ranked)

    # Finalize: strip trailing spaces, merge duplicate cleaned strings, score full final text with LM
    final_merged: list[dict[str, float]] = []
    final_pending: set[str] = set()
    for i in range(n_trials):
        merged: dict[str, float] = {}
        for p, (pb, pnb) in beams_per_trial[i].items():
            clean = " ".join(p.strip().split())
            ctc = _logaddexp(pb, pnb)
            merged[clean] = _logaddexp(merged[clean], ctc) if clean in merged else ctc
        final_merged.append(merged)
        if use_lm:
            for clean in merged:
                if clean and clean not in lm_vals:
                    final_pending.add(clean)

    if use_lm and final_pending:
        pending_list = sorted(final_pending)
        scores = lm_scorer.score_batch(pending_list)  # type: ignore[union-attr]
        for txt, sc in zip(pending_list, scores):
            lm_vals[txt] = sc

    results: list[BeamResult] = []
    for i in range(n_trials):
        scored = []
        for clean, ctc in final_merged[i].items():
            lm_s = lm_vals.get(clean, 0.0) if use_lm else 0.0
            n_w = len(clean.split()) if clean else 0
            tot = ctc + (alpha * lm_s if use_lm else 0.0) + beta * n_w
            scored.append((clean, tot, ctc, lm_s, n_w))
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            results.append(BeamResult("", 0.0, 0.0, 0.0, 0.0, 99.0, 0, []))
            continue

        best_clean, best_tot, best_ctc, best_lm, best_nw = scored[0]
        # Beam posterior mass of top-1 among final beams
        max_s = scored[0][1]
        denom = sum(math.exp(max(-60.0, s[1] - max_s)) for s in scored)
        post = 1.0 / max(denom, 1e-12)
        nll_pw = (-best_lm / best_nw) if (use_lm and best_nw > 0) else 99.0
        results.append(
            BeamResult(
                text=best_clean,
                total_score=best_tot,
                ctc_score=best_ctc,
                lm_score=best_lm,
                beam_posterior=post,
                lm_nll_per_word=nll_pw,
                n_words=best_nw,
                top_beams=[(s[0], s[1]) for s in scored[:5]],
            )
        )
    return results


def decode_log_probs_in_chunks(
    log_probs_list: Sequence[np.ndarray],
    tok: CharTokenizer,
    lm_scorer: LMScorer | None = None,
    *,
    chunk_size: int = 32,
    beam_width: int = 24,
    alpha: float = 0.8,
    beta: float = 0.5,
    top_k_chars: int = 6,
) -> list[BeamResult]:
    """Decode an arbitrary list of `(T_i, V)` log-prob arrays in lockstep chunks."""
    out: list[BeamResult] = []
    for start in range(0, len(log_probs_list), chunk_size):
        out.extend(
            ctc_prefix_beam_search_batch(
                log_probs_list[start : start + chunk_size],
                tok,
                lm_scorer,
                beam_width=beam_width,
                alpha=alpha,
                beta=beta,
                top_k_chars=top_k_chars,
            )
        )
    return out

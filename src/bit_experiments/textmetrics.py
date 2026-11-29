"""Sentence-decoding metrics shared by every Phase 4 model (one implementation, same normalization).

WER follows BIT's eval_llm.py exactly: strip everything except letters, hyphens, apostrophes and
spaces, lowercase, then word-level edit distance summed over trials / total reference words.
"""

from __future__ import annotations

import re

import editdistance


def normalize(sentence: str) -> str:
    """BIT's remove_punctuation (eval_llm.py)."""
    s = re.sub(r"[^a-zA-Z\- ']", "", sentence or "")
    s = s.replace("- ", " ").lower().replace("--", "").replace(" '", "'").strip()
    return " ".join(w for w in s.split() if w)


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize(ref).split(), normalize(hyp).split()
    return editdistance.eval(r, h), len(r)


def wer(refs: list[str], hyps: list[str]) -> float:
    """Aggregate WER (total edits / total reference words), as BIT reports it."""
    errs = [word_errors(r, h) for r, h in zip(refs, hyps, strict=True)]
    return sum(e for e, _ in errs) / max(sum(n for _, n in errs), 1)


def char_errors(ref: str, hyp: str) -> tuple[int, int]:
    """Character edit distance on BIT-normalized generated text, including spaces."""
    r, h = normalize(ref), normalize(hyp)
    return editdistance.eval(r, h), len(r)


def cer(refs: list[str], hyps: list[str]) -> float:
    """Corpus character edits per normalized reference character."""
    errors = [char_errors(r, h) for r, h in zip(refs, hyps, strict=True)]
    return sum(e for e, _ in errors) / max(sum(n for _, n in errors), 1)


def align_ref_words_full(ref: str, hyp: str) -> tuple[list[tuple[str, str, str | None]], int]:
    """Fewest-edit word Levenshtein alignment breaking ties toward max exact hits.

    Returns `(ref_alignment, n_insertions)` where `ref_alignment` is a list of
    `(ref_word, status, decoded_word_or_None)` with status in {'ok', 'sub', 'del'}.
    """
    r = normalize(ref).split()
    h = normalize(hyp).split()
    m, n = len(r), len(h)
    dp = [[(0, 0)] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = (i, 0)
        back[i][0] = 2
    for j in range(1, n + 1):
        dp[0][j] = (j, 0)
        back[0][j] = 3
    for i in range(1, m + 1):
        ri = r[i - 1]
        for j in range(1, n + 1):
            hj = h[j - 1]
            c_diag = (dp[i - 1][j - 1][0] + (0 if ri == hj else 1), dp[i - 1][j - 1][1] - (1 if ri == hj else 0))
            c_up = (dp[i - 1][j][0] + 1, dp[i - 1][j][1])
            c_left = (dp[i][j - 1][0] + 1, dp[i][j - 1][1])
            best, b_op = c_diag, 1
            if c_up < best:
                best, b_op = c_up, 2
            if c_left < best:
                best, b_op = c_left, 3
            dp[i][j] = best
            back[i][j] = b_op

    out: list[tuple[str, str, str | None]] = []
    n_ins = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 1:
            out.append((r[i - 1], "ok" if r[i - 1] == h[j - 1] else "sub", h[j - 1]))
            i -= 1
            j -= 1
        elif op == 2:
            out.append((r[i - 1], "del", None))
            i -= 1
        else:
            n_ins += 1
            j -= 1
    out.reverse()
    return out, n_ins

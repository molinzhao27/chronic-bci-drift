"""Unit tests for open-vocab CTC LM beam search, Fable/Astra blocker fixes, and Go/No-Go gate primitives."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lietrack_clinical_and_anatomy as lca  # noqa: E402
import lietrack_gonogo_gate as lgg  # noqa: E402
from bit_experiments import ctc_lm_decoder, subword_ctc  # noqa: E402


class _MockLM:
    def __init__(self, preferred: dict[str, float]):
        self.preferred = preferred
        self.calls = 0

    def score_batch(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            out.append(self.preferred[t] if t in self.preferred else -12.0 * max(1, len(t.split())))
        return out


def _make_logits_for_sequence(seq_tokens: list[int], vocab_size: int = 28, peak: float = 8.0) -> np.ndarray:
    arr = np.full((len(seq_tokens), vocab_size), -peak, dtype=np.float32)
    for t, tid in enumerate(seq_tokens):
        arr[t, tid] = peak
    m = arr.max(axis=-1, keepdims=True)
    return arr - (m + np.log(np.exp(arr - m).sum(axis=-1, keepdims=True)))


def test_ctc_beam_search_repeated_letters_and_high_blank_folding():
    tok = subword_ctc.CharTokenizer()
    p = tok.piece_to_id
    seq = [0, p["h"], p["e"], p["l"], 0, 0, p["l"], p["o"], 0]
    lp = _make_logits_for_sequence(seq, vocab_size=tok.vocab_size, peak=10.0)
    assert math.exp(float(lp[4, 0])) > 0.999
    res = ctc_lm_decoder.ctc_prefix_beam_search_batch([lp], tok, lm_scorer=None, beam_width=8)
    assert res[0].text == "hello"


def test_b1_repeated_and_leading_spaces_match_exact_ctc_loss():
    """Fable B1 regression test: multi-frame held spaces and leading spaces preserve CTC mass."""
    tok = subword_ctc.CharTokenizer()
    p = tok.piece_to_id

    # 1. "hi" + 3 space frames (p=0.9) + "yo": compare beam CTC score against exact F.ctc_loss
    T, V = 7, tok.vocab_size
    probs = np.full((T, V), (1.0 - 0.9) / (V - 1), dtype=np.float32)
    for t, ch in enumerate(["h", "i", " ", " ", " ", "y", "o"]):
        probs[t, p[ch]] = 0.9
    lp = np.log(probs)
    res = ctc_lm_decoder.ctc_prefix_beam_search_batch([lp], tok, lm_scorer=None, beam_width=16)
    assert res[0].text == "hi yo"
    target = torch.tensor(tok.encode("hi yo"), dtype=torch.long)
    exact_lp = -float(
        F.ctc_loss(
            torch.from_numpy(lp).unsqueeze(1),  # (T, 1, V)
            target.unsqueeze(0),
            torch.tensor([T], dtype=torch.long),
            torch.tensor([len(target)], dtype=torch.long),
            blank=0,
            reduction="sum",
        ).item()
    )
    assert abs(res[0].ctc_score - exact_lp) < 0.08, f"beam={res[0].ctc_score} vs exact={exact_lp}"

    # 2. Leading spaces: "  hi" must decode to "hi" (matching greedy), not "a hi"
    probs2 = np.full((4, V), (1.0 - 0.9) / (V - 1), dtype=np.float32)
    for t, ch in enumerate([" ", " ", "h", "i"]):
        probs2[t, p[ch]] = 0.9
    res2 = ctc_lm_decoder.ctc_prefix_beam_search_batch([np.log(probs2)], tok, lm_scorer=None, beam_width=16)
    assert res2[0].text == "hi"


def test_b2_apostrophe_free_ctc_wer():
    sc = subword_ctc.score_ctc_predictions(["it's really isn't hard"], ["it s really isn t hard"])
    assert sc["cer"] == 0.0
    assert sc["ctc_wer"] == 0.0
    assert sc["ctc_exact"] == 1.0


def test_ctc_beam_search_word_boundary_lm_disambiguates_and_batches_identically():
    tok = subword_ctc.CharTokenizer()
    p = tok.piece_to_id
    seq1 = [p["t"], p["h"], p["e"], p[" "], p["c"], p["a"], p["t"]]
    lp1 = _make_logits_for_sequence(seq1, vocab_size=tok.vocab_size, peak=8.0)
    lp1[4] = np.full(tok.vocab_size, -10.0, dtype=np.float32)
    lp1[4, p["k"]] = math.log(0.55)
    lp1[4, p["c"]] = math.log(0.45)

    seq2 = [p["h"], p["e"], p["l"], 0, p["l"], p["o"], p[" "], p["w"], p["o"], p["r"], p["l"], p["d"]]
    lp2 = _make_logits_for_sequence(seq2, vocab_size=tok.vocab_size, peak=8.0)

    lm = _MockLM({"the": -1.0, "the cat": -2.0, "the kat": -15.0, "hello": -1.0, "hello world": -2.0})
    batch_res = ctc_lm_decoder.ctc_prefix_beam_search_batch([lp1, lp2], tok, lm_scorer=lm, beam_width=16, alpha=1.0, beta=0.5)
    single_res0 = ctc_lm_decoder.ctc_prefix_beam_search_batch([lp1], tok, lm_scorer=lm, beam_width=16, alpha=1.0, beta=0.5)[0]

    assert batch_res[0].text == "the cat"
    assert batch_res[1].text == "hello world"
    assert batch_res[0].text == single_res0.text
    assert abs(batch_res[0].total_score - single_res0.total_score) < 1e-5


def test_b3_pinned_folding_and_active_sum_l2():
    rng = np.random.default_rng(1)
    r0, dim = 4, 16
    raw = rng.standard_normal((r0, dim, dim))
    B_r = raw - np.swapaxes(raw, -1, -2)
    B_s = rng.standard_normal((r0, dim))
    B_c = rng.standard_normal((r0, dim))
    orig_pinned = B_r.copy()

    cur_r, cur_s, cur_c = B_r.copy(), B_s.copy(), B_c.copy()
    for _ in range(15):
        m = rng.standard_normal((dim, dim)) * 5.0
        cur_r, cur_s, cur_c, folded = lgg.fold_residual_pinned(
            cur_r, cur_s, cur_c, m - m.T, np.zeros(dim), np.zeros(dim),
            pinned_rank=r0, max_tail=4, min_rel_norm=0.2,
        )
        assert folded
    # Pinned basis MUST remain untouched and total rank capped at r0 + max_tail
    assert cur_r.shape[0] == r0 + 4
    assert np.allclose(cur_r[:r0], orig_pinned)

    # Active sum-reduced L2 check: gradient wrt residual under l2_res_sum=0.1 is non-trivial
    ad0 = lgg.CleanLieAdapter(np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim), B_r, B_s, B_c, l2_res_sum=0.0)
    ad1 = lgg.CleanLieAdapter(np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim), B_r, B_s, B_c, l2_res_sum=1.0)
    with torch.no_grad():
        init = torch.randn(dim, dim) * 0.2
        ad0.res_skew_raw.copy_(init)
        ad1.res_skew_raw.copy_(init)
    assert float(ad0.reg_loss().item()) == 0.0
    assert float(ad1.reg_loss().item()) > 1.0


def test_b4_rolling_affine_init_and_chaining_exact():
    rng = np.random.default_rng(2)
    dim = 12
    m = rng.standard_normal((dim, dim)) * 0.1
    sk0 = m - m.T
    sh0 = rng.standard_normal(dim) * 0.2
    sc0 = rng.standard_normal(dim) * 0.1

    ad_so = lgg.CleanLieAdapter(sk0, sh0, sc0, np.zeros((0, dim, dim)), np.zeros((0, dim)), np.zeros((0, dim)), use_residual=False)
    A0, b0 = lgg.RollingAffineAdapter.init_from_so_state(sk0, sh0, sc0)
    ad_af = lgg.RollingAffineAdapter(A0, b0)

    x = torch.randn(3, 5, dim)
    assert float((ad_so(x) - ad_af(x)).abs().max()) < 1e-5

    # Chaining check
    with torch.no_grad():
        ad_af.delta_w.copy_(torch.randn(dim, dim) * 0.05)
        ad_af.delta_b.copy_(torch.randn(dim) * 0.05)
    y_day1 = ad_af(x)
    A1, b1 = ad_af.export_chained_numpy()
    ad_af2 = lgg.RollingAffineAdapter(A1, b1)
    assert float((y_day1 - ad_af2(x)).abs().max()) < 1e-5


def test_wire_preserving_masks_and_causal_pool():
    masks = lgg.build_wire_preserving_masks(shuffle_seeds=(42, 43))
    assert int(masks["full_so512"].sum()) // 2 == 512 * 511 // 2
    assert int(masks["anatomical_4x_so128"].sum()) // 2 == 4 * 128 * 127 // 2
    assert int(masks["same_wire_256x_so2"].sum()) // 2 == 256
    wires = np.arange(256)
    for k in ("anatomical_4x_so128", "wire_shuffled_4x_so128_s42", "wire_shuffled_4x_so128_s43"):
        m = masks[k]
        assert int(m.sum()) // 2 == 4 * 128 * 127 // 2
        # ALL 256/256 physical wires must keep their TX<->SBP pair intact!
        assert int(m[wires, wires + 256].sum()) == 256

    # Causal block filter test
    tr = [{"block": b, "id": b} for b in (1, 2, 3, 5, 7)]
    va = [{"block": 4}, {"block": 6}]
    pool, info = lgg.causal_support_pool(tr, va)
    assert [r["block"] for r in pool] == [1, 2, 3]
    assert info["mode"] == "strict_earlier_blocks"

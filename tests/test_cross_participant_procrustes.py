"""Unit tests for cross-participant Procrustes + DTW alignment and strict fit/eval disjointness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cross_participant_procrustes as xpp  # noqa: E402
import procrustes_swap as ps  # noqa: E402


def test_iterative_procrustes_dtw_recovers_rotation_under_tempo_and_warp():
    rng = np.random.default_rng(7)
    d = 16
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    scale = 1.7
    mu_x = rng.standard_normal(d)
    mu_y = rng.standard_normal(d)

    # Generate 20 smooth synthetic sentences with ~2.5x length difference and non-uniform local warp
    donor_spans, recip_spans = [], []
    for _ in range(20):
        t_base = 24
        # Smooth trajectory in latent space
        raw = np.cumsum(rng.standard_normal((t_base, d)), axis=0)
        # Donor has shorter length + mild monotonic warp; recipient is ~2.5x longer + rotated/scaled
        t_don = int(rng.integers(18, 28))
        t_rec = int(rng.integers(45, 70))
        x_base = xpp.resample_span(raw, t_don)
        # Non-linear warp on recipient: slower start, faster end
        u = np.linspace(0.0, 1.0, t_rec) ** 1.35
        idx = (u * (t_base - 1)).astype(np.float64)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, t_base - 1)
        w = (idx - lo)[:, None]
        y_base = ((1.0 - w) * raw[lo] + w * raw[hi]).astype(np.float64)

        x = (x_base.astype(np.float64) + mu_x).astype(np.float32)
        y = (scale * (y_base @ Q) + mu_y).astype(np.float32)
        donor_spans.append(x)
        recip_spans.append(y)

    X_u, Y_u = xpp.build_uniform_pairs(donor_spans, recip_spans, n_bins=24)
    map_u = ps.fit_map(X_u, Y_u, "procrustes")
    map_dtw_mse, map_dtw_vn, _, _ = xpp.fit_iterative_procrustes_dtw(donor_spans, recip_spans, n_bins=24, n_iters=4)

    # True rotation error should be dramatically smaller after DTW refinement!
    A_true = scale * Q
    err_u = np.linalg.norm(map_u.A - A_true) / np.linalg.norm(A_true)
    err_dtw = np.linalg.norm(map_dtw_mse.A - A_true) / np.linalg.norm(A_true)
    err_vn = np.linalg.norm(map_dtw_vn.A - A_true) / np.linalg.norm(A_true)
    assert err_dtw < 0.08
    assert err_vn < 0.08
    assert err_dtw < err_u
    assert abs(map_dtw_vn.meta["scale"] - scale) < 0.15


def test_match_shared_sentences_is_normalized_and_disjoint_from_remaining():
    t15_val = ["Hello, world!", "This is unique.", "I don't know.", "Hello world"]
    t12_tr = ["hello world", "some other line", "i don't know"]
    pairs, fit_set = xpp.match_shared_sentences(t15_val, t12_tr)
    assert len(pairs) == 3  # indices 0, 2, 3 match
    assert fit_set == {"hello world", "i don't know"}
    remaining = [s for s in t15_val if xpp.normalize(s) not in fit_set]
    assert remaining == ["This is unique."]

"""Unit tests for longitudinal SO(D) drift-manifold subspace packing, PCA projection, and traversal adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import longitudinal_drift_traversal as ldt  # noqa: E402


def test_skew_triu_packing_is_exact_isometry():
    rng = np.random.default_rng(7)
    G = rng.standard_normal((5, 16, 16))
    S = 0.5 * (G - np.swapaxes(G, -1, -2))
    packed = ldt.pack_skew_triu(S)
    assert packed.shape == (5, 16 * 15 // 2)
    unpacked = ldt.unpack_skew_triu(packed, 16)
    assert np.allclose(unpacked, S, atol=1e-10)
    # Euclidean norm of packed vector equals exact Frobenius norm of skew matrix
    for i in range(5):
        assert np.isclose(np.linalg.norm(packed[i]), np.linalg.norm(S[i], "fro"), atol=1e-10)
    # Eigenvalue-based geodesic distance matches exact logm Frobenius norm
    import longitudinal_geodesic_drift as lgd
    Q1, Q2 = lgd.so_exp(S[0]), lgd.so_exp(S[1])
    assert np.isclose(ldt.so_geodesic_dist(Q1, Q2), np.linalg.norm(lgd.so_log(Q1.T @ Q2), "fro"), atol=1e-7)


def test_tangent_subspace_captures_true_low_rank_future_drift():
    rng = np.random.default_rng(11)
    d = 12
    # Construct a true 3-dimensional Lie-algebra drift subspace in so(12)
    raw_B = rng.standard_normal((3, d, d)) * 0.1
    true_B = 0.5 * (raw_B - np.swapaxes(raw_B, -1, -2))
    coords = rng.standard_normal((20, 3))
    skews = np.einsum("nk,kij->nij", coords, true_B)
    shifts = rng.standard_normal((20, 3)) @ rng.standard_normal((3, d)) * 0.1
    scales = rng.standard_normal((20, 3)) @ rng.standard_normal((3, d)) * 0.05

    basis = ldt.fit_tangent_subspace(skews[:14], shifts[:14], scales[:14])
    fut_rot = ldt.pack_skew_triu(skews[14:]) - basis["rot_mean"]
    r2 = ldt.oos_variance_captured(fut_rot, basis["rot_Vt"], [1, 2, 3, 5])
    assert r2["3"] > 0.999
    assert r2["1"] < 0.9


def test_subspace_drift_adapter_identity_and_grad():
    rng = np.random.default_rng(3)
    d = 10
    G0 = rng.standard_normal((d, d)) * 0.05
    sk0 = 0.5 * (G0 - G0.T)
    sh0 = rng.standard_normal(d) * 0.1
    sc0 = rng.standard_normal(d) * 0.05
    Gb = rng.standard_normal((4, d, d)) * 0.05
    B_rot = 0.5 * (Gb - np.swapaxes(Gb, -1, -2))
    B_sh = rng.standard_normal((4, d)) * 0.1
    B_sc = rng.standard_normal((4, d)) * 0.05

    ad = ldt.SubspaceDriftAdapter(sk0, sh0, sc0, B_rot, B_sh, B_sc, decoupled=False, l2_trust=1e-2)
    x = torch.randn(3, 8, d)
    y = ad(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    (y.pow(2).mean() + ad.reg_loss()).backward()
    assert ad.c.grad is not None and ad.c.grad.abs().sum() > 0

    ad_dec = ldt.SubspaceDriftAdapter(sk0, sh0, sc0, B_rot, B_sh, B_sc, decoupled=True, l2_trust=1e-2)
    y2 = ad_dec(x)
    (y2.pow(2).mean() + ad_dec.reg_loss()).backward()
    assert ad_dec.c_rot.grad is not None and ad_dec.c_sh.grad is not None and ad_dec.c_sc.grad is not None

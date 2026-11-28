"""Unit tests for SO(D) Lie-group geodesic interpolation and extrapolation helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import longitudinal_geodesic_drift as lgd  # noqa: E402


def test_so_geodesic_interpolation_and_extrapolation_are_exact_on_constant_velocity_flow():
    rng = np.random.default_rng(42)
    d = 12
    G = rng.standard_normal((d, d)) * 0.15
    Omega = 0.5 * (G - G.T)  # constant velocity generator in so(d)

    R12 = lgd.so_exp(1.0 * Omega)
    R13 = lgd.so_exp(2.0 * Omega)

    # Half of 1->3 recovers 1->2 exactly
    R12_hat = lgd.so_power(R13, 0.5)
    assert np.allclose(R12_hat, R12, atol=1e-6)
    assert np.allclose(R12_hat.T @ R12_hat, np.eye(d), atol=1e-6)
    assert abs(np.linalg.det(R12_hat) - 1.0) < 1e-6

    # Applying 1->2 twice (extrapolation) recovers 1->3 exactly
    R13_hat = lgd.so_power(R12, 2.0)
    assert np.allclose(R13_hat, R13, atol=1e-6)

    # Lie-algebra tangent cosine between 1->2 and 2->3 is +1.0
    W12 = lgd.so_log(R12)
    W23 = lgd.so_log(R12.T @ R13)
    assert lgd.lie_cosine(W12, W23) > 0.9999
    # Also works on 1D drift vectors (shift / log_scale)
    assert abs(lgd.lie_cosine(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) - 1.0) < 1e-6


def test_special_orthogonal_procrustes_always_has_det_plus_one():
    rng = np.random.default_rng(7)
    d = 8
    X = rng.standard_normal((50, d))
    # Force an improper reflection in the target
    refl = np.eye(d)
    refl[0, 0] = -1.0
    Y = X @ refl + 0.01 * rng.standard_normal((50, d))
    R, _, _, _ = lgd.fit_special_orthogonal_procrustes(X, Y)
    assert abs(np.linalg.det(R) - 1.0) < 1e-6
    W = lgd.so_log(R)
    assert np.allclose(lgd.so_exp(W), R, atol=1e-5)

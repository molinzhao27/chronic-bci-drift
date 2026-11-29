"""Unit tests for SharedLieDriftManifold and unsupervised covariance moment matching."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import shared_lie_manifold as slm  # noqa: E402


def test_shared_lie_manifold_identity_init_and_grad():
    m = slm.SharedLieDriftManifold(num_days=6, dim=16, rank=4, l2_gen=1e-3, l2_coord=1e-3, lambda_smooth=1e-2)
    x = torch.randn(4, 12, 16)
    days = torch.tensor([0, 2, 5, 1])

    # At initialization coords=0 and base=0 -> exact identity regardless of nonzero generator init
    with m.using(days):
        y0 = m(x)
    assert torch.allclose(y0, x, atol=1e-5)

    # Nonzero coords produce exact SO(D) rotations + smooth gradient flow
    with torch.no_grad():
        m.coords.normal_(0.0, 0.2)
    with m.using(days):
        y1 = m(x)
    assert not torch.allclose(y1, x)
    (y1.pow(2).mean() + m.reg_loss()).backward()
    assert m.coords.grad is not None and m.coords.grad.abs().sum() > 0
    assert m.gen_skew_raw.grad is not None and m.gen_skew_raw.grad.abs().sum() > 0

    exp = m.export_numpy()
    assert exp["skews"].shape == (6, 16, 16)
    assert exp["B_rot"].shape == (4, 16, 16)
    assert np.allclose(exp["skews"], -np.swapaxes(exp["skews"], -1, -2), atol=1e-10)

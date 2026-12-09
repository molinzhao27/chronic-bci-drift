import numpy as np
import pytest

from bit_experiments import drift_nulls as dn


def test_cayley_is_a_proper_rotation():
    rng = np.random.default_rng(0)
    q = dn.cayley(0.3 * dn.skew(rng, 20))
    assert np.allclose(q @ q.T, np.eye(20), atol=1e-10)
    assert np.isclose(np.linalg.det(q), 1.0)


def test_angle_distance_zero_for_same_subspace_and_near_ceiling_for_random():
    rng = np.random.default_rng(1)
    u = np.linalg.qr(rng.standard_normal((512, 16)))[0]
    rot = np.linalg.qr(rng.standard_normal((16, 16)))[0]
    assert dn.angle_dist(u, u @ rot) < 1e-6
    v = np.linalg.qr(rng.standard_normal((512, 16)))[0]
    assert 5.5 < dn.angle_dist(u, v) < 5.9


def test_pure_rotation_leaves_no_spectral_change_but_a_stretch_does():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((30, 200))
    c = a @ a.T / 200
    q = dn.haar(rng, 30)
    t, s = dn.change(dn.log_cov(c), dn.log_cov(q @ c @ q.T))
    assert t > 1.0 and s < 1e-8
    m = np.diag(np.linspace(0.5, 2, 30))
    t2, s2 = dn.change(dn.log_cov(c), dn.log_cov(m @ c @ m.T))
    assert s2 > 0.05 * t2


def test_unit_wishart_mean_is_identity():
    rng = np.random.default_rng(3)
    for n in (50, 8):  # Bartlett branch and direct branch
        mean = np.mean([dn.unit_wishart(rng, 10, n) for _ in range(3000)], axis=0)
        assert np.allclose(mean, np.eye(10), atol=0.06)


def test_standardize_gives_unit_diagonal():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((12, 40))
    c = a @ a.T
    assert np.allclose(np.diag(dn.standardize(c, np.diag(c))), 1)


def test_noiseless_small_step_brownian_recovers_half_exponent():
    """Far from the ceiling, distance between subspaces of a Brownian rotation grows like lag^0.5."""
    ordinals = np.array([0, 2, 5, 9, 16, 30, 50, 90, 150, 260, 400])
    d = 96
    lam = np.linspace(3, 0.2, d)
    ctx = dict(ordinals=ordinals, n_odd=[1000] * 11, n_even=[1000] * 11, lam=lam, c=1.0,
               edges=[1, 4, 12, 40, 120, 401])
    betas = [dn.simulate("M0", dict(sigma=0.0015), ctx, seed=s, noiseless=True)["beta"] for s in range(4)]
    assert 0.4 < np.mean(betas) < 0.6


@pytest.mark.parametrize("model,params", [("M1", dict(sigma=0.01, m=12)), ("M2", dict(s=0.01, theta=0.05)),
                                          ("M3", dict(sigma=0.002, tau=0.01))])
def test_other_models_return_rotations(model, params):
    rng = np.random.default_rng(5)
    qs = dn.drift_path(model, params, np.array([0, 3, 10]), rng, 24)
    for q in qs:
        assert np.allclose(q @ q.T, np.eye(24), atol=1e-8)
        assert np.isclose(np.linalg.det(q), 1.0)


def test_planted_rotation_has_smaller_spectral_fraction_than_generic_map():
    rng = np.random.default_rng(6)
    halves = []
    for _ in range(4):
        a, b = rng.standard_normal((20, 400)), rng.standard_normal((20, 400))
        halves.append((np.corrcoef(a), np.corrcoef(b)))
    rot = dn.calibrate_planted(halves, 5.0, "rot", seed=0, iters=20)
    gen = dn.calibrate_planted(halves, 5.0, "gen", seed=0, iters=20)
    assert rot["f"] < gen["f"]

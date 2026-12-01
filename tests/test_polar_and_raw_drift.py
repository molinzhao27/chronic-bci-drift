"""Train-only, decoder-free drift and right polar ablations on known synthetic inputs."""
import json
import sys
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_polar_and_raw_drift as analysis
from bit_experiments.drift_statistics import pair_statistics


@pytest.mark.parametrize("channels", [512, 256])
def test_polar_reconstructs_including_reflections_and_cross_array_energy(channels):
    rng = np.random.default_rng(120)
    u = np.eye(channels)
    # Cross from array 0 to array 1. Mix paired TX and SBP within array 0.
    for i, j, angle in [(0, 64, .6), (1, 1 + channels // 2, .8)]:
        c, s = np.cos(angle), np.sin(angle)
        u[np.ix_([i, j], [i, j])] = [[c, -s], [s, c]]
    u[:, -1] *= -1
    x = rng.normal(size=(channels, 4)) / channels
    p = np.diag(np.linspace(.2, 2, channels)) + x @ x.T
    a = u @ p
    maps, audit = analysis.polar_components(a)
    assert linalg.norm(maps["orthogonal"] @ maps["symmetric"] - a) < 1e-5
    assert linalg.norm(maps["orthogonal"].T @ maps["orthogonal"] - np.eye(channels)) < 1e-5
    assert linalg.norm(maps["symmetric"] - p) < 1e-9
    assert audit["cross_array_energy"] == pytest.approx(2 * np.sin(.6)**2)
    fraction = audit["cross_array_energy"] / channels
    assert audit["cross_array_energy_fraction"] == pytest.approx(fraction)
    assert audit["block_diagonal_energy_fraction"] == pytest.approx(1. - fraction)
    assert audit["det_u"] == pytest.approx(-1.)
    assert audit["chance_block_diagonal_fraction"] == pytest.approx(128. / channels)
    assert 0. <= audit["delta_block_diagonal_energy_fraction"] <= 1.
    blocks = maps["block_so"]
    from bit_experiments.fettuccine_whisper import array_channel_groups
    group = np.empty(channels, dtype=int)
    for d, grp in enumerate(array_channel_groups(channels).numpy()):
        group[grp] = d
    assert not np.any(blocks[group[:, None] != group])
    for d in range(channels // 128):
        block = blocks[np.ix_(group == d, group == d)]
        assert linalg.norm(block.T @ block - np.eye(128)) < 1e-5
        assert np.linalg.det(block) == pytest.approx(1.)


def session_dates():
    lo, hi = analysis.HIATUS
    return np.r_[lo + np.arange(-90, 1, 10), hi + np.arange(0, 100, 10)]


def test_raw_cache_distances_match_direct_calculation_and_cli_lock(tmp_path):
    dates = session_dates()
    args = ["--parts", "raw", "--out", str(tmp_path), "--val-only"]
    for flags in (["--split", "test"], ["--allow-test"]):
        with pytest.raises(SystemExit):
            analysis.parser().parse_args(args + flags)
    rng = np.random.default_rng(654)
    trials = [rng.normal(loc=d * .01, scale=1 + .02 * d, size=(24 + d, 4)) for d in range(len(dates))]
    for subject in ("t15", "t12"):
        path = tmp_path / f"{subject}.h5"
        with h5py.File(path, "w") as f:
            f.attrs["dataset"] = analysis.DATASETS[subject]
            g = f.create_group("train")
            g["offsets"] = np.r_[0, np.cumsum([len(x) for x in trials])]
            g["spikes"] = np.concatenate(trials)
            g["day_idx"] = np.arange(len(dates))
            g["day"] = [json.dumps(date.fromordinal(int(d)).isoformat().split("-")) for d in dates]
        args += [f"--{subject}-cache", str(path)]
    analysis.run(analysis.parser().parse_args(args + ["--top-k", "2", "--n-boot", "40", "--n-perm", "39"]))
    first, second = trials[:2]
    cov_a, cov_b = np.cov(first.T), np.cov(second.T)
    pa, pb = [linalg.eigh(c)[1][:, -2:] for c in (cov_a, cov_b)]
    for subject in ("t15", "t12"):
        res = json.loads((tmp_path / f"raw_{subject}.json").read_text())
        row = res["pairs"][0]
        assert row["mean_l2"] == pytest.approx(linalg.norm(first.mean(0) - second.mean(0)))
        assert row["std_l2"] == pytest.approx(linalg.norm(first.std(0, ddof=1) - second.std(0, ddof=1)))
        assert row["log_gain_l2"] == pytest.approx(linalg.norm(.5 * np.log((cov_a.diagonal() + 1e-6) /
                                                                           (cov_b.diagonal() + 1e-6))))
        assert row["covariance_fro"] == pytest.approx(linalg.norm(cov_a - cov_b))
        log_covs = [linalg.logm(c + np.eye(4) * 1e-6) for c in (cov_a, cov_b)]
        assert row["covariance_log_euclidean"] == pytest.approx(linalg.norm(log_covs[0] - log_covs[1]))
        assert row["pca_angle_l2_rad"] == pytest.approx(linalg.norm(linalg.subspace_angles(pa, pb)))
        assert row["lag_days"] == 10
        for fit in res["fits"].values():
            assert fit["all_pairs"]["n_pairs"] == 190
            assert 0 < fit["all_pairs"]["permutation_p"] <= 1
            assert len(fit["all_pairs"]["ci95"]) == 2
            if subject == "t15":
                assert fit["excluding_hiatus"]["n_pairs"] == 90
            else:
                assert "excluding_hiatus" not in fit


def test_w2_refit_removes_only_crossing_pairs_for_all_ranks(tmp_path):
    dates = session_dates()
    i, j = np.triu_indices(len(dates), 1)
    lag = dates[j] - dates[i]
    side = analysis.hiatus_strata(dates)
    for rank in (0, 4, 8):
        # Within each era mean distance equals mean lag in every occupied bin.
        d2 = lag.astype(float)
        d2[side[i] != side[j]] *= 50 + rank
        stats = pair_statistics(dates, d2, analysis.lag_edges(dates, "t15"), n_boot=40, n_perm=39)
        result = dict(dataset="t15", rank=rank, sessions=[dict(date=date.fromordinal(int(d)).isoformat()) for d in dates],
                      pair_squared_geodesics=d2.tolist(), **stats)
        (tmp_path / f"w2_t15_r{rank}.json").write_text(json.dumps(result))
    analysis.run(analysis.parser().parse_args(["--parts", "w2", "--val-only", "--out", str(tmp_path), "--w2-dir",
                                               str(tmp_path), "--n-boot", "40", "--n-perm", "39"]))
    for r in json.loads((tmp_path / "w2_t15_hiatus.json").read_text()):
        assert r["archived_beta"] == r["all_pairs"]["beta"]
        assert r["all_pairs"]["ci95"] == r["archived_ci95"]
        assert r["all_pairs"]["beta"] > 1.
        assert r["excluding_hiatus"]["beta"] == pytest.approx(1.)
        assert r["excluding_hiatus"]["ci95"] == pytest.approx([1., 1.])
        assert r["excluding_hiatus"]["n_pairs"] == 90
    del result["pair_squared_geodesics"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="aggregate lag bins"):
        analysis.refit_w2(path, dict(n_boot=40, n_perm=39))


def test_archive_calendar_and_zero_drift():
    path = ROOT / "results/mechinterp/phase2/drift_workshop_controls/w2_t15_r0.json"
    days = json.loads(path.read_text())["sessions"]
    dates = np.array([date.fromisoformat(d["date"]).toordinal() for d in days])
    pair_count = len(dates) * (len(dates) - 1) // 2
    fits = analysis.fits(dates, np.zeros(pair_count), analysis.lag_edges(dates, "t15"), t15=True,
                         resampling=dict(n_boot=10, n_perm=10), allow_undefined=True)
    assert analysis.HIATUS[1] - analysis.HIATUS[0] == 166
    assert fits["all_pairs"]["n_pairs"] == 990 and fits["excluding_hiatus"]["n_pairs"] == 756
    assert fits["excluding_hiatus"]["beta"] is None and fits["excluding_hiatus"]["permutation_p"] is None

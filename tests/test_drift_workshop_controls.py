"""CPU regressions for the optimizer, session inference, and paired evaluation cohort."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import drift_workshop_controls as w


def adapters(rank=0):
    rng = np.random.default_rng(56)
    dim = 8
    raw = rng.normal(scale=0.1, size=(dim, dim))
    anchor = (raw - raw.T, rng.normal(size=dim), rng.normal(scale=0.2, size=dim))
    raw_b = rng.normal(scale=0.1, size=(rank, dim, dim))
    basis = (raw_b - raw_b.transpose(0, 2, 1), np.zeros((rank, dim)), np.zeros((rank, dim)))
    so = w.MatchedLie(*anchor, *basis, l2_res_sum=w.LAMBDA)
    af = w.gate.RollingAffineAdapter(
        *w.gate.RollingAffineAdapter.init_from_so_state(*anchor), l2_res_sum=w.LAMBDA
    )
    return so, af


def test_matrix_l2_matches_full_frobenius_and_gradient():
    so, af = adapters()
    rng = torch.Generator().manual_seed(71)
    raw = torch.randn(8, 8, generator=rng)
    with torch.no_grad():
        so.res_skew_raw.copy_(raw)
        af.delta_w.copy_(raw - raw.T)
    expected = 0.5 * w.LAMBDA * (raw - raw.T).square().sum()
    torch.testing.assert_close(so.reg_loss(), expected)
    torch.testing.assert_close(af.reg_loss(), expected)
    so.reg_loss().backward()
    af.reg_loss().backward()
    torch.testing.assert_close(so.res_skew_raw.grad, af.delta_w.grad - af.delta_w.grad.T)


def linear_map(adapter):
    x = torch.eye(8).unsqueeze(0)
    return (adapter(x) - adapter(torch.zeros_like(x))).detach()


@pytest.mark.parametrize("rank", [0, 2])
def test_measured_adam_steps_match_actual_forward_on_paired_minibatches(rank):
    so, af = adapters(rank)
    opts = w.w1_optimizers(so, af)
    rng = torch.Generator().manual_seed(6)
    for step in range(5):
        x = torch.randn(5, 4, 8, generator=rng)
        target = torch.randn(x.shape, generator=rng)
        before = [linear_map(a) for a in (so, af)]
        for opt, ad in zip(opts, (so, af)):
            opt.zero_grad()
            ((ad(x) - target).square().mean() + ad.reg_loss()).backward()
        row = w.matched_step(so, af, opts)
        actual = [float((linear_map(a) - b).norm()) for a, b in zip((so, af), before)]
        assert row["so_delta_W_fro"] == pytest.approx(actual[0], abs=6e-7)
        assert row["affine_delta_W_fro"] == pytest.approx(actual[1], abs=6e-7)
        assert actual[1] == pytest.approx(actual[0], abs=8e-7)
        assert row["affine_matrix_l2"] == pytest.approx(0.5 * w.LAMBDA * row["affine_residual_fro"] ** 2)
        assert row["so_matrix_l2"] == pytest.approx(0.5 * w.LAMBDA * row["so_residual_fro"] ** 2)
        if step == 0:
            assert row["affine_proposal_delta_W_fro"] != pytest.approx(actual[0], rel=1e-4)


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.smooth_and_noise = torch.nn.Identity()

    def forward(self, spikes, mask, timestamp, dataset, force_mask):
        return self.smooth_and_noise(spikes), mask


def test_w1_ctc_integration_logs_every_step_and_restores_encoder():
    rng = np.random.default_rng(8)
    ndt = torch.nn.Module()
    ndt.encoder = TinyEncoder()
    smooth = ndt.encoder.smooth_and_noise
    tok = w.subword_ctc.CharTokenizer()
    head = torch.nn.Linear(8, tok.vocab_size)
    w.gate.ldt._freeze_model(ndt, head)
    data = w.SessionData({}, {}, np.array([]), (ndt, head), tok, 0, torch.device("cpu"), Path("."), 1)
    support = [{"sentence": "hi", "spikes": rng.normal(size=(12, 8))} for _ in range(5)]
    b = w.gate.s1.collate_ctc(support, *data.fit_args)
    logs = w.fit_matched_pair(data, b, *adapters(), steps=3)
    assert len(logs) == 3
    assert all(row["so_delta_W_fro"] > 0 for row in logs)
    assert all(row["affine_delta_W_fro"] == pytest.approx(row["so_delta_W_fro"], rel=1e-4) for row in logs)
    assert ndt.encoder.smooth_and_noise is smooth
    b["target_lengths"].zero_()
    with pytest.raises(ValueError, match="no valid"):
        w.fit_matched_pair(data, b, *adapters(), steps=1)
    assert ndt.encoder.smooth_and_noise is smooth


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def test_lag_msd_uses_squared_geodesics_and_real_calendar_bin_means():
    dates = np.array([0, 1, 4, 8])
    q = [rot(0.1 * d) for d in dates]
    i, j = np.triu_indices(4, 1)
    lag = dates[j] - dates[i]
    d2 = [w.gate.ldt.so_geodesic_dist(q[a], q[b]) ** 2 for a, b in zip(i, j)]
    bins = w.binned_msd(lag, d2, [1, 4, 5, 7, 9])
    assert [b["n_pairs"] for b in bins] == [2, 2, 2]
    assert [b["mean_days"] for b in bins] == [2, 4, 7.5]
    assert [b["mean_geo_msd"] for b in bins] == pytest.approx([0.1, 0.32, 1.13])
    with pytest.raises(ValueError, match="cover"):
        w.binned_msd(lag, d2, [1, 8])


def test_split_half_refits_disjoint_chronological_trials_and_measures_floor():
    rows = [{"block": b, "trial": t, "angle": 0.1 * b} for b, t in [(4, 0), (1, 2), (1, 1), (5, 1), (4, 2)]]
    seen = []

    def fit(part, *, target_steps, batch_size):
        assert (target_steps, batch_size) == (15, 32)
        seen.append([(r["block"], r["trial"]) for r in part])
        return rot(np.mean([r["angle"] for r in part]))

    full, floor = w.fit_day_and_halves(rows, fit)
    assert seen[1] == [(1, 1), (1, 2)]
    assert seen[2] == [(4, 0), (4, 2), (5, 1)]
    assert seen[0] == seen[1] + seen[2]
    np.testing.assert_allclose(full, rot(0.3))
    assert floor["split_half_geo_msd"] == pytest.approx(2 * (1.3 / 3 - 0.1) ** 2)
    with pytest.raises(ValueError, match="distinct"):
        w.fit_day_and_halves([rows[0], rows[0]], fit)


def test_past_manifold_rotation_keeps_fp32_under_encoder_autocast(monkeypatch):
    real_exp = torch.matrix_exp
    seen = []

    def record(matrix):
        seen.append(matrix.dtype)
        return real_exp(matrix)

    monkeypatch.setattr(torch, "matrix_exp", record)
    manifold = w.gate.slm.SharedLieDriftManifold(num_days=3, dim=8, rank=4)
    with torch.no_grad():
        manifold.coords.normal_()
    x = torch.randn(3, 10, 8)
    with manifold.using(torch.arange(3)):
        reference = manifold(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            rotated = manifold(x)
    assert seen == [torch.float32, torch.float32]
    torch.testing.assert_close(rotated, reference, rtol=0, atol=0)


def test_session_block_bootstrap_matches_explicit_endpoint_resampling():
    dates = np.arange(24) * 3
    angles = 0.09 * np.sin(dates / 8) + dates / 300
    edges = [1, 8, 22, 75]
    stats = w.drift_statistics(dates, [rot(v) for v in angles], edges, n_boot=50, n_perm=10, seed=12)
    rng = np.random.default_rng(12)
    slopes = []
    for _ in range(50):
        starts = rng.integers(24, size=8)
        sampled = [(s + k) % 24 for s in starts for k in range(3)]
        # Enumerate actual repeated endpoints without using the implementation's pair weights.
        pairs = [(a, b) for i, a in enumerate(sampled) for b in sampled[i + 1 :] if a != b]
        lags = [abs(dates[a] - dates[b]) for a, b in pairs]
        d2 = [2 * (angles[a] - angles[b]) ** 2 for a, b in pairs]
        slopes.append(w.beta_geo(w.binned_msd(lags, d2, edges)))
    assert stats["beta_geo_ci95"] == pytest.approx(np.percentile(slopes, [2.5, 97.5]))


def test_brownian_vs_shuffled_with_day_blocks_and_permutation_rank():
    rng = np.random.default_rng(378)
    dates = np.cumsum(rng.integers(1, 5, 48)) + 700000
    # Independent Brownian coordinates on commuting SO(2) factors; dt sets increment variance.
    theta = np.cumsum(
        0.012 * rng.normal(size=(48, 12)) * np.sqrt(np.diff(dates, prepend=dates[0]))[:, None], axis=0
    )
    q = [block_diag(*(rot(t) for t in row)) for row in theta]
    edges = [1, 4, 8, 16, 32, 64, int(np.ptp(dates)) + 1]
    obs = w.drift_statistics(dates, q, edges, n_boot=200)
    shuffled = w.drift_statistics(dates, [q[k] for k in rng.permutation(len(q))], edges, n_boot=200)
    assert 0.65 < obs["beta_geo"] < 1.35
    assert abs(shuffled["beta_geo"]) < 0.25
    assert obs["beta_geo_ci95"][0] > shuffled["beta_geo_ci95"][1]
    assert obs["block_length_sessions"] == 4
    assert obs["valid_bootstrap_replicates"] == 200
    assert len(obs["null_beta_geo"]) == 1000
    assert obs["p_greater"] == (1 + sum(b >= obs["beta_geo"] for b in obs["null_beta_geo"])) / 1001
    assert obs["p_greater"] == 1 / 1001
    assert shuffled["p_greater"] > 0.05


def test_w3_strict_cohorts_matched_supports_and_metrics(monkeypatch, tmp_path):
    sizes = {30: 1, 31: 5, 32: 19, 33: 20, 34: 21, 35: 0, 36: 20}
    train = {d: [dict(block=1, trial=i, spikes=None) for i in range(n)] +
                [dict(block=3, trial=n, spikes=None)] for d, n in sizes.items()}
    val = {d: [dict(block=b, trial=i, spikes=None) for i, b in enumerate([6, 3])] for d in range(30, 36)}
    pools, audit = w.causal_cohort(train, val, sizes)
    assert audit[35]["reason"] == "no_earlier_block" and audit[36]["reason"] == "no_eval"
    data = w.SessionData(train, val, np.array([]), (None, None), None, 0, torch.device("cpu"), tmp_path, 30)
    matrices, vectors = np.zeros((8, 2, 2)), np.zeros((8, 2))
    coords = np.zeros((30, 8))
    exp = dict(coords=coords, B_rot=matrices, B_sh=vectors, B_sc=vectors,
               skews=np.zeros((30, 2, 2)), shifts=np.zeros((30, 2)), scales=np.zeros((30, 2)))
    monkeypatch.setattr(w, "manifold", lambda *args: (exp, tmp_path / "lie.npz"))
    np.savez(tmp_path / "affine_manifold_r8.npz", **exp, A_basis=matrices, Ws=exp["skews"])
    support_log = []
    def optimize(ndt, head, rows, adapter, *args, steps, **kwargs):
        assert all(r["block"] == 1 for r in rows)
        if steps != 100:
            support_log.append([(r["block"], r["trial"]) for r in rows])
        return adapter

    def score(data, day, rows, adapter, scorer, name, seed):
        return [dict(day=day, block=r["block"], trial=r["trial"], method=name, seed=seed,
                     ref="a", lm="" if name == "affinetrack_nofold" else "a", greedy="a") for r in rows]

    monkeypatch.setattr(w.gate, "optimize_clean_adapter", optimize)
    monkeypatch.setattr(w, "score_day", score)
    w.run_w3(data, pools, audit, tmp_path, None)
    for i in range(0, len(support_log), 3):
        assert support_log[i] == support_log[i + 1] == support_log[i + 2]
    report = json.loads((tmp_path / "w3.json").read_text())
    anchors = report["paired"]
    assert len(anchors) == 6 and sum("shift_scale_only" in k for k in anchors) == 3
    assert all((s["n_days"], s["n_trials"]) == (5, 10) for s in anchors.values())
    arms = report["tracking"]
    for name, days, shots in [("full", [30, 31, 32, 33, 34], None), ("k5", [31, 32, 33, 34], 5),
                              ("k20", [33, 34], 20), ("full_on_k20_days", [33, 34], None),
                              ("k5_on_k20_days", [33, 34], 5)]:
        arm = arms[name]
        assert arm["days"] == days and arm["n_days"] == len(days) and arm["steps"] == 40
        assert arm["eligible_eval_trials"] == len(days) * 2
        assert arm["eligible_calibration_trials"] == sum(sizes[d] for d in days)
        assert len(arm["per_day"]) == len(days) * len(w.SEEDS) * 3
        for metric in arm["per_day"]:
            assert metric["n_support"] == (shots or sizes[metric["day"]])
            assert metric["lm_ctc_wer_pct"] == (100 if metric["method"] == "affinetrack_nofold" else 0)
        assert len(arm["paired"]) == 3
        assert all(c["n_trials"] == len(days) * 2 for c in arm["paired"].values())
    common = report["matched_20_shot_cohort"]
    assert all(arms[key]["days"] == [33, 34] for key in common.values())
    assert all(a["block_trial"] == b["block_trial"][:5] for a, b in
               zip(arms[common["k5"]]["supports"], arms["k20"]["supports"], strict=True))


def test_clustered_cis_pair_by_id_and_collapse_seed_replicates():
    def pred(d, t, ref, hyp):
        return {"day": d, "block": 0, "trial": t, "ref": ref, "lm": hyp, "greedy": hyp}

    a = [pred(0, 0, "it's", "it s"), pred(1, 0, "a", ""), pred(1, 1, "a", "a")]
    b = [dict(r, lm=r["ref"], greedy=r["ref"]) for r in a]
    stats = w.clustered_comparison([a, b, a[::-1]], [b], n_boot=1000)
    metric = stats["lm_ctc_wer"]
    assert stats["n_trials"] == 3 and stats["n_days"] == 2
    assert metric["diff_pp"] == pytest.approx(100 * (2 / 3) / 4)
    assert metric["trial_ci95_pp"] != metric["day_ci95_pp"]
    duplicate = w.clustered_comparison([a, b, a] * 2, [b] * 3, n_boot=1000)
    assert stats == duplicate
    with pytest.raises(ValueError, match="same trials"):
        w.clustered_comparison([a], [b[:-1]])
    with pytest.raises(ValueError, match="duplicate"):
        w.clustered_comparison([a], [[b[0], b[0]]])


def test_t15_loader_preserves_bit_val_order_and_physical_trial_ids(tmp_path):
    session = tmp_path / w.DATASETS["t15"] / "hdf5_data_final/t15.2023.08.13"
    session.mkdir(parents=True)
    for split in ["train", "val"]:
        with h5py.File(session / f"data_{split}.hdf5", "w") as fp:
            for t in [2, 11, 1, 3]:
                g = fp.create_group(f"trial_{t}")
                g.attrs.update(block_num=2, trial_num=t, sentence_label="It's NEW!")
                g["input_features"] = np.full((2, 512), t)
    ds = w.load_t15(tmp_path)
    assert [r["trial"] for r in ds["train"]] == [1, 11, 2, 3]
    assert [r["trial"] for r in ds["val"]] == [11, 3]
    row = w.materialize(ds["val"])[0]
    assert row["block"] == 1 and row["sentence"] == "it's new" and row["day"] == (2023, 8, 13)
    assert np.all(row["spikes"] == 11) and row["spikes"].dtype == np.float32


def test_split_half_actual_ctc_fits_share_only_frozen_basis(tmp_path):
    rng = np.random.default_rng(73)
    tok = w.subword_ctc.CharTokenizer()
    encoder = torch.nn.Module()
    encoder.encoder = TinyEncoder()
    smooth = encoder.encoder.smooth_and_noise
    head = torch.nn.Linear(8, tok.vocab_size)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(rng.normal(size=head.weight.shape)))
        head.bias.zero_()
    data = w.SessionData({}, {}, np.array([]), (encoder, head), tok, 0, torch.device("cpu"), tmp_path, 1)
    raw = rng.normal(scale=0.3, size=(4, 8, 8))
    basis = (raw - raw.transpose(0, 2, 1), np.zeros((4, 8)), np.zeros((4, 8)))
    base = (np.zeros((8, 8)), np.zeros(8), np.zeros(8))
    rows = [
        {"block": 0, "trial": i, "sentence": "ab" if i < 3 else "cd", "spikes": rng.normal(size=(12, 8))}
        for i in range(6)
    ]

    def fit(part, **kwargs):
        return w.fit_rotation(part, data=data, base=base, basis=basis, **kwargs)

    full, floor = w.fit_day_and_halves(rows, fit)
    np.testing.assert_allclose(full.T @ full, np.eye(8), atol=1e-10)
    expected = w.gate.ldt.so_geodesic_dist(fit(rows[:3]), fit(rows[3:])) ** 2
    assert floor["split_half_geo_msd"] == pytest.approx(expected)
    assert expected > 0.01
    assert encoder.encoder.smooth_and_noise is smooth


def test_missing_t12_archive_uses_pc_cache_and_only_first_six_days_for_m0(tmp_path, monkeypatch):
    cache = tmp_path / "data/t12_b2t24_cache.h5"
    cache.parent.mkdir()
    cache.touch()
    rows = [{"day_idx": d, "day": (2020, 1, d + 1), "block": 1} for d in range(24)]

    def load(dataset, raw, path):
        assert path == cache
        return {"train": [r.copy() for r in rows], "val": [r.copy() for r in rows]}

    def make_model(*args, **kwargs):
        ndt = torch.nn.Module()
        ndt.encoder = TinyEncoder()
        return ndt, torch.nn.Linear(8, 28)

    def train(label, tr, va, *args, **kwargs):
        assert [r["day_idx"] for r in tr] == [r["day_idx"] for r in va] == list(range(6))
        return (*make_model(), {"best_epoch": 80})

    monkeypatch.setattr(w.gate.slm, "load_chronological_dataset", load)
    monkeypatch.setattr(w.gate.lgd, "train_era_encoder", train)
    monkeypatch.setattr(w.gate.lgd, "build_ctc_model", make_model)
    data = w.load_sessions("t12", tmp_path, tmp_path, torch.device("cpu"))
    assert data.model_path == tmp_path / "t12_rebuilt/m0_ckpt.pt"
    assert data.past == 16 and data.model_path.is_file()
    monkeypatch.setattr(w.gate.lgd, "train_era_encoder", lambda *a, **kw: pytest.fail("unexpected refit"))
    assert w.load_sessions("t12", tmp_path, tmp_path, torch.device("cpu")).model_path == data.model_path


def test_full_space_halves_take_exact_adam_steps_from_identity(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    tok = w.subword_ctc.CharTokenizer()
    ndt = torch.nn.Module()
    ndt.encoder = TinyEncoder()
    head = torch.nn.Linear(3, tok.vocab_size)
    data = w.SessionData({}, {}, np.array([]), (ndt, head), tok, 0, torch.device("cpu"), tmp_path, 1)
    base = (np.zeros((3, 3)), np.zeros(3), np.zeros(3))
    basis = tuple(np.empty((0, *a.shape)) for a in base)
    rows = [dict(block=0, trial=i, sentence="ab", spikes=rng.normal(size=(12, 3))) for i in range(7)]
    steps = []
    real_step = torch.optim.Adam.step
    def step(opt, *args, **kwargs):
        if steps[-1] == 0:
            assert all(torch.count_nonzero(p) == 0 for p in opt.param_groups[0]["params"])
        steps[-1] += 1
        return real_step(opt, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    def fit(rows, **kwargs):
        steps.append(0)
        return w.fit_rotation(rows, data=data, base=base, basis=basis, **kwargs)
    full, floor = w.fit_day_and_halves(rows, fit, full_epochs=3, batch_size=3)
    assert steps == [9, 9, 9] and floor["adam_steps_per_fit"] == 9
    assert floor["split_half_geo_msd"] > 0
    assert not np.allclose(full, np.eye(3))
    np.testing.assert_allclose(full @ full.T, np.eye(3), atol=1e-9)


def test_w2_scoped_inference_and_signed_excess(tmp_path, monkeypatch):
    dates = np.arange(24) * 4 + 700000
    past = 12
    data = w.SessionData({d: [dict(day=d, spikes=np.zeros((1, 2)))] for d in range(len(dates))},
                         {}, dates, (), None, 0, torch.device("cpu"), tmp_path, past)
    def manifold(data, rank, out):
        return dict(base_skew=np.zeros((2, 2)), base_shift=np.zeros(2), base_scale=np.zeros(2),
                    B_rot=np.zeros((rank, 2, 2)), B_sh=np.zeros((rank, 2)), B_sc=np.zeros((rank, 2)),
                    coords=np.zeros((past, rank))), out / f"r{rank}.npz"
    monkeypatch.setattr(w, "manifold", manifold)
    seen = []
    def fit(rows, fit):
        rank = len(fit.keywords["basis"][0])
        seen.append(rank)
        d = rows[0]["day"]
        # A step at the basis boundary only in the projected trajectories.
        return rot(d / 50 + (1 if rank and d >= past else 0)), dict(split_half_geo_msd=.001 if d < past else .5)
    monkeypatch.setattr(w, "fit_day_and_halves", fit)
    stats = w.pair_statistics
    with monkeypatch.context() as patch:
        patch.setattr(w, "pair_statistics", lambda *args: stats(*args, n_boot=100, n_perm=50))
        w.run_w2(data, "t12", tmp_path)
    assert seen == [rank for rank in (0, 4, 8) for _ in dates]
    for rank in (0, 4, 8):
        report = json.loads((tmp_path / f"w2_t12_r{rank}.json").read_text())
        assert (report["manifold"] is None) == (rank == 0)
        if rank == 0:
            assert report["beta_geo"] == pytest.approx(2, abs=.1)
        for start, key, floor in [(0, "within_past", .001), (past, "within_future", .5)]:
            scoped = report[key]
            subset = dates[start:start + past]
            independent = w.drift_statistics(subset, [rot(d / 50) for d in range(start, start + past)],
                                            [1, 10, 20, 35, 55, 80, 93], n_boot=100, n_perm=50)
            assert scoped["n_days"] == 12 and scoped["n_pairs"] == 66
            for metric in ("beta_geo", "beta_geo_ci95", "null_beta_geo", "p_greater"):
                assert scoped[metric] == pytest.approx(independent[metric])
            assert scoped["zero_lag_msd"] == pytest.approx(floor)
            assert all(b["excess_geo_msd"] == pytest.approx(b["mean_geo_msd"] - floor) for b in scoped["bins"])
        assert report["within_future"]["beta_geo_excess"] is None
        assert report["within_past"]["beta_geo_excess"] is not None


def test_workshop_default_assets_follow_checkout(monkeypatch, tmp_path):
    class Loaded(Exception):
        pass
    def load(subject, root, out, device, *args):
        assert root == Path(w.__file__).resolve().parents[1]
        raise Loaded
    monkeypatch.setattr(w, "load_sessions", load)
    with pytest.raises(Loaded):
        w.main(["--parts", "w2", "--device", "cpu", "--out", str(tmp_path)])

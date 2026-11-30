"""Causal T15 self-training, physical trial identity, and sequential group constraints."""

import csv
import json
import sys
from pathlib import Path

import h5py
import jsonschema
import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_unsupervised_lie_recal as runner

from bit_experiments import subword_ctc
from bit_experiments import unsupervised_lie_recal as u

w = runner.w


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.smooth_and_noise = nn.Identity()

    def forward(self, spikes, mask, timestamps, dataset, force_mask):
        assert not force_mask
        return self.smooth_and_noise(spikes), mask


class Scorer:
    def score_batch(self, texts):
        return [-len(t.split()) for t in texts]


def stage(dim=8):
    torch.manual_seed(17)
    ndt = nn.Module()
    ndt.encoder = Encoder()
    tok = subword_ctc.CharTokenizer()
    model = ndt, nn.Linear(dim, tok.vocab_size)
    return u.Stage1(model, tok, 0, torch.device("cpu"), w.gate.s1.collate_ctc, Scorer(), w.BEAM)


def trials(day, block, n, dim=8):
    rng = np.random.default_rng(100 * day + block)
    return [
        {
            "day_idx": day,
            "block": block,
            "trial": t,
            "sentence": "ab",
            "spikes": rng.normal(size=(6 + t % 3, dim)).astype("f"),
        }
        for t in range(n)
    ]


class HiddenReference(dict):
    def __getitem__(self, key):
        if key == "sentence":
            raise AssertionError("Unsupervised code read the reference")
        return super().__getitem__(key)

    def get(self, key, *args):
        if key == "sentence":
            raise AssertionError("Unsupervised code read the reference")
        return super().get(key, *args)


@pytest.mark.parametrize("decoder", ["ctc_greedy", "ctc_lm"])
def test_unsupervised_weights_bit_identical_under_changed_or_forbidden_labels(decoder):
    model = stage()
    rows = trials(0, 0, 6)
    head_before = model.head.weight.clone()
    states = []
    for calibration in [
        rows,
        [dict(r, sentence="different reference") for r in rows],
        [HiddenReference(r) for r in rows],
    ]:
        adapter = u.Affine(8)
        support = u.pseudo_support(model, calibration, adapter, decoder, u.Gate("all"), 4)
        count, _, _ = u.update(model, adapter, support, seed=42, steps=2, lr=0.001, batch_size=3)
        assert count == 2 and not torch.equal(adapter.weight, torch.eye(8))
        states.append([p.detach().clone() for p in adapter.parameters()])
    assert all(torch.equal(a, b) for run in states[1:] for a, b in zip(states[0], run))
    assert torch.equal(head_before, model.head.weight) and model.head.weight.grad is None
    assert isinstance(model.encoder.smooth_and_noise, nn.Identity)


@pytest.mark.parametrize("blocks", [1, 4])
def test_512_dim_sequential_rotations_keep_orientation_and_exact_physical_boundaries(blocks):
    model = stage(512)
    adapter = u.Rotation(512, blocks)
    previous = torch.eye(512)
    area = (torch.arange(512) % 256) // 64
    for day in range(3):
        support = u.pseudo_support(model, trials(day, 0, 2, 512), adapter, "ctc_greedy", u.Gate("all"), 2)
        u.update(model, adapter, support, seed=42, steps=1, lr=0.001, batch_size=2)
        with torch.no_grad():
            weight = adapter.effective_weight()
            torch.testing.assert_close(adapter(torch.eye(512)[None])[0], weight)
            assert not torch.equal(weight, previous)
            previous = weight.clone()
            torch.testing.assert_close(weight.T @ weight, torch.eye(512), rtol=0.0, atol=3e-5)
            assert torch.linalg.det(weight.double()).item() == pytest.approx(1.0, abs=1e-4)
            if blocks == 4:
                assert torch.count_nonzero(weight[area[:, None] != area]) == 0
                assert weight[:64, 256:320].abs().max() > 0


def test_confidence_uses_only_valid_frames_and_handles_empty_soft_and_top_gates():
    model = stage()
    adapter = u.Affine(8)
    rows = trials(1, 1, 6)
    for score in ("entropy", "max_prob"):
        _, _, together = model.decode(rows, adapter, 6, False, score)
        _, _, separate = model.decode(rows, adapter, 1, False, score)
        np.testing.assert_allclose(together, separate, atol=1e-6)
        top = u.pseudo_support(model, rows, adapter, "ctc_greedy", u.Gate("top", score, 0.5), 6)
        assert {t for _, t in top.ids} == set(np.argsort(together)[-3:])
        soft = u.pseudo_support(model, rows, adapter, "ctc_greedy", u.Gate("soft", score), 6)
        assert len(soft.rows) == 6 and soft.weights[np.argmax(together)] > soft.weights[np.argmin(together)]
        empty = u.pseudo_support(model, rows, adapter, "ctc_greedy", u.Gate("top", score, 0.0), 6)
        assert u.update(model, adapter, empty, seed=42, steps=40, lr=0.001, batch_size=3) == (0, [], [])
        assert torch.equal(adapter.weight, torch.eye(8))
    assert len(u.Gate().select([np.nan])[0]) == 0


def test_three_day_benchmark_and_artifact_schema(tmp_path):
    model = stage()
    train = {d: trials(d, 1, 6) + trials(d, 4, 2) for d in [1, 2, 3]}
    val = {1: trials(1, 3, 2), 3: trials(3, 3, 2)}
    dates = np.array([738600, 738800, 738850, 739180])
    data = w.SessionData(train, val, dates, (), model.tok, 0, model.device, tmp_path, 1)
    pools, audit = w.causal_cohort(train, val, train)
    cfg = runner.Settings(steps=2, batch_size=3, seeds=(42, 43))
    runner.run(data, model, pools, audit, tmp_path, cfg, dim=8)
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    jsonschema.validate(trajectory, json.loads((tmp_path / "trajectory.schema.json").read_text()))
    report = json.loads((tmp_path / "statistics.json").read_text())
    assert report["days"] == [1, 3]
    rows = trajectory["days"]
    assert len(rows) == 3 * 2 * (len(runner.METHODS) + 2 * len(runner.BUDGETS))
    assert all(r["metrics"] is None for r in rows if r["day"] == 2)
    for r in rows:
        assert all(b < 3 for b, _ in r["support_block_trial"]) or r["day"] == 2
        if r["label_budget"] is None:
            assert r["n_labels"] == 0
        if r["method"] == "affine_frob_matched_corp":
            assert len(r["matched_steps"]) == 2
            for m in r["matched_steps"]:
                assert m["so_delta_W_fro"] == pytest.approx(m["affine_delta_W_fro"], abs=1e-6)
        if r["method"] == "no_recal" or r["label_budget"] == 0:
            assert r["weight_from_identity_fro"] == r["steps"] == 0
    for r in rows:
        if r["day"] == 1:
            assert r["start_weight_from_identity_fro"] == 0
        else:
            previous = next(
                p
                for p in rows
                if (p["day"], p["seed"], p["method"]) == (r["day"] - 1, r["seed"], r["method"])
            )
            assert r["start_weight_from_identity_fro"] == previous["weight_from_identity_fro"]
    for day in [1, 2, 3]:
        daily = {r["method"]: r for r in rows if r["day"] == day and r["seed"] == 42}
        for k in runner.BUDGETS:
            ids = daily[f"affine_k{k}"]["support_block_trial"]
            assert ids == daily["ortho4x128_k50"]["support_block_trial"][:k]
            assert len(ids) == min(k, daily["affine_k50"]["n_available"])
    with (tmp_path / "predictions.csv").open() as f:
        preds = list(csv.DictReader(f))
    assert len(preds) == 4 * 2 * (len(runner.METHODS) + 2 * len(runner.BUDGETS)) and all(p["block"] == "3" for p in preds)
    assert len({tuple(p[k] for k in ("day", "block", "trial", "method", "seed")) for p in preds}) == len(
        preds
    )
    pair = report["paired"]["no_recal_minus_affine_corp"]["lm_ctc_wer"]
    assert (pair["sign_patterns"], pair["n_boot"]) == (4, 10000)
    assert report["drift"]["affine_corp"]["greedy_cer"]["late_days"] == [3]
    assert (tmp_path / "protocol.json").is_file()


def test_exact_sign_flip_and_calendar_slope():
    a, b = [[2, 10], [4, 10], [8, 10]], [[1, 10], [3, 10], [7, 10]]
    test = u.paired_days(a, b)
    assert test["p_two_sided"] == 0.25 and test["paired_day_ci95_pp"] == pytest.approx([10, 10])
    assert u.paired_days(a, a)["p_two_sided"] == 1.0
    drift = u.drift_diagnostics([0, 1, 2], a, [1000, 1030, 1090], [8, 9, 15])
    assert drift["late_minus_early_pp"] == 50
    assert drift["slope_pp_per_month"] == pytest.approx(20 * 30.44 / 30)


def test_lazy_loader_never_needs_test_groups_or_transcripts(tmp_path):
    root = tmp_path / w.DATASETS["t15"] / "hdf5_data_final/t15.2023.08.13"
    root.mkdir(parents=True)
    keep = np.random.RandomState(42).permutation(6)[:3]
    for split in ("train", "val"):
        with h5py.File(root / f"data_{split}.hdf5", "w") as f:
            for i in range(6):
                g = f.create_group(str(i))
                if split == "train" or i in keep:
                    g.attrs.update(trial_num=i, block_num=1)
    (root / "data_test.hdf5").write_bytes(b"forbidden")
    ds = w.load_t15(tmp_path, defer_labels=True)
    assert [r["trial"] for r in ds["val"]] == keep.tolist()
    assert all("sentence" not in r for split in ds.values() for r in split)


def test_cli_requires_explicit_val_only():
    with pytest.raises(SystemExit):
        runner.main([])

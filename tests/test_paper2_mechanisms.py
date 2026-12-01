"""Offline analysis of the record formats emitted by both recalibration evaluators."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import analyze_paper2_mechanisms as mech
import eval_fettuccine_recal as bench
from bit_experiments import fettuccine_data as fd
from test_fettuccine_whisper import make_cache


@pytest.mark.parametrize("finetune,seq", [("fettuccine_finetune", "fettuccine_seq_finetune"),
                                          ("full_finetune", "seq_finetune")])
def test_comparison_directions(finetune, seq):
    carry = "shift_scale_ortho4x128_seq"
    reset = "shift_scale_ortho4x128"
    methods = [seq, carry, reset, "ortho4x128", "ortho4x128_seq"]
    for order in (methods, methods[::-1]):
        pairs = bench.contrast_pairs(order, finetune)
        assert {(carry, seq), (carry, reset), ("ortho4x128_seq", "ortho4x128")} <= set(pairs)
        assert (reset, carry) not in pairs


@pytest.mark.parametrize("channels", [256, 512])
def test_polar_heatmap_exact_energy_and_day_weighting(tmp_path, channels):
    # For T12, TX 32..95 share a physical array despite crossing the contiguous 64 boundary.
    # TX 0 and 96 belong to the other array. For T15 each array is contiguous.
    a, b, c = (32, 95, 96) if channels == 256 else (0, 63, 64)
    half = channels // 2
    matrix = np.eye(channels)
    matrix[np.ix_([a, b], [a, b])] = [[0, 1], [-1, 0]]  # within array, all TX
    matrix[np.ix_([c, a + half], [c, a + half])] = [[0, 1], [-1, 0]]  # cross array and modality
    paths = []
    for seed, day, weight in ((42, 1, matrix), (43, 1, matrix), (42, 2, np.eye(channels))):
        path = tmp_path / f"s{seed}" / f"day{day}.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save(dict(weight=torch.from_numpy(weight), day=day), path)
        paths.append(path)
    heat, stats = mech.polar_heatmap(paths, channels, "abc", None)
    np.testing.assert_allclose(heat, np.abs(matrix - np.eye(channels)) / 2, atol=1e-13)
    assert stats["energy_fractions"] == pytest.approx(dict(within_array=6/8, cross_array=2/8,
                                                            tx_to_tx=5/8, sbp_to_sbp=1/8, tx_sbp_cross=2/8))
    assert stats["samples"][-1]["within_array"] is None
    assert stats["squared_frobenius"] == pytest.approx(16)
    assert len(stats["array_blocks"]) == (channels // 128)**2


def fixture_run(tmp_path):
    cache = tmp_path / "cache.h5"
    make_cache(cache, "willett_2023_text", 256)
    with h5py.File(cache, "r+") as h5:
        h5["train/sentence"][:] = ["BLUE!", "other", "ignore", "RED.", "green", "yellow", "later"]
        h5["val/sentence"][:] = ["red blue red blue", "past", "RED!"]
        train, val = fd.CacheSplit(h5, "train"), fd.CacheSplit(h5, "val")
        run = dict(dataset=train.dataset, in_channels=256, settings=dict(split="val"),
                   manifest=fd.manifest(train, val, pretrain_max_day=0))
    directory = tmp_path / "recal"
    directory.mkdir()
    fd.write_json(directory / "run.json", run)
    opts = mech.parser().parse_args(["--cache", str(cache), "--recal-dir", str(directory),
                                     "--out", str(tmp_path / "report"), "--val-only"])
    return directory, opts


def test_whisper_clinical_curve_and_exact_observed_vocabulary(tmp_path):
    directory, opts = fixture_run(tmp_path)
    sessions = []
    predictions = [dict(day=1, trial_id=2, ref="RED!", hyp="bed"),
                   dict(day=2, trial_id=0, ref="red blue red blue", hyp="red glue red blue")]
    for method, k in (("shift_scale_ortho4x128_seq", "1"), ("zero_shot", "0"), ("prev_session_zero_shot", "all")):
        folder = directory / method / f"k{k}" / "s42"
        fd.write_rows(folder / "val_greedy_real.csv", predictions)
        selections = {}
        for day, pred in enumerate(predictions, 1):
            # Same-day observed words are red on day 1 and yellow on day 2.
            source = day - 1 if method == "prev_session_zero_shot" else day
            ids = [] if k == "0" else [0 if source == 0 else 3 if source == 1 else 5]
            selections[day] = dict(status="scored", calibration_day=source, observed_train_ids=ids)
            sessions.append(dict(day=day, k=k, method=method, calibration_day=source, seed=42,
                                 calibration_minutes=0 if k == "0" else day, **fd.metrics([pred])))
        fd.write_json(folder / "selections.json", selections)
    opts.whisper_size = "base"  # legacy CSVs predate recorded parameter counts
    fd.write_rows(directory / "per_session.csv", sessions)
    affine = directory / "affine/k50/s42/day2.pt"
    affine.parent.mkdir(parents=True)
    torch.save(dict(delta_weight=torch.zeros(256, 256)), affine)
    mech.run(opts)
    report = json.loads((opts.out / "mechanisms.json").read_text())
    seq = report["calibration_curve"][0]
    assert seq["pooled_wer"] == 2/5 and seq["pooled_cer"] == 2/20
    assert seq["mean_calibration_minutes"] == seq["median_calibration_minutes"] == 1.5
    assert seq["trainable_parameters"] == 256 * 130
    days = report["vocabulary_splits"]
    assert days[0]["seen_in_cal_wer"] == 1 and days[0]["unseen_in_cal_wer"] is None
    assert days[1]["seen_words"] == 0 and days[1]["unseen_in_cal_wer"] == .25
    assert all(r["seen_in_cal_wer"] is None for r in days[2:4])
    assert days[5]["seen_words"] == days[5]["unseen_words"] == 2
    assert days[5]["seen_in_cal_wer"] == 0 and days[5]["unseen_in_cal_wer"] == .5
    assert not report["missing_vocabulary_inputs"]
    assert report["polar_heatmap"]["maps"] == 1
    assert np.load(opts.out / "mean_abs_delta_u.npy").shape == (256, 256)
    assert len(mech.read_rows(opts.out / "polar_array_blocks.csv")) == 4
    assert len(mech.read_rows(opts.out / "vocabulary_splits.csv")) == 6


def test_insertions_deletions_and_empty_references():
    rows = [dict(ref="one two three", hyp="extra one three more"), dict(ref="", hyp="noise")]
    split = mech.vocabulary_split(rows, {"one"})
    assert split["seen_insertions"] == 1 and split["unseen_insertions"] == 1
    assert split["unseen_reference_errors"] == 1 and split["unanchored_insertions"] == 1
    assert split["seen_in_cal_wer"] == split["unseen_in_cal_wer"] == 1


def test_ctc_per_curve_does_not_use_vocabulary_inputs(tmp_path):
    directory, opts = fixture_run(tmp_path)
    rows = [dict(method="full_finetune", k="all", seed=42, day=d, per=e/n, edits=e, phonemes=n,
                 calibration_minutes=m, trials=1, trainable_parameters=123)
            for d, e, n, m in [(1, 3, 3, 5), (2, 1, 7, 15)]]
    fd.write_rows(directory / "per_session.csv", rows)
    report = mech.run(opts)
    row, = report["calibration_curve"]
    assert row["pooled_per"] == .4 and row["mean_calibration_minutes"] == 10
    assert row["trainable_parameters"] == 123 and row["phonemes"] == 10
    assert not report["vocabulary_splits"] and report["polar_heatmap"] is None

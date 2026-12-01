"""CPU integration tests for both CTC decoder families and physical array layouts."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_ctc_recal as bench
import train_ctc_recal as trainer
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments import phoneme_frames


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def miniature(monkeypatch):
    # Real upstream encoder and true five-layer GRU, reduced widths for optimizer tests.
    real_config = ctc.stage1.bit_sentence_config
    def tiny_config(*args):
        config = real_config(*args)
        encoder = config["model"]["encoder"]["encoder"]
        encoder["transformer"].update(n_layers=1, hidden_size=16, n_heads=2, inter_size=24)
        encoder["embedder"]["max_F"] = 128
        return config
    monkeypatch.setattr(ctc.stage1, "bit_sentence_config", tiny_config)
    init = ctc.GruCTC.__init__
    monkeypatch.setattr(ctc.GruCTC, "__init__", lambda self, channels: init(self, channels, hidden=8))
    # Offline fixture uses fixed, hand-transcribed ARPAbet (including word-final SIL).
    phones = {"go": [15, 25, 40], "see": [29, 18, 40]}
    monkeypatch.setattr(phoneme_frames, "bit_phoneme_sequences",
                        lambda sentences, vocab: [phones[text] for text in sentences])


def make_cache(path, dataset):
    rng = np.random.default_rng(5)
    channels = ctc.DATASETS[dataset][0]
    with h5py.File(path, "w") as cache:
        cache.attrs["dataset"] = dataset
        for split in ("train", "val"):
            g = cache.create_group(split)
            blocks = [3, 2, 0, 1, 4, 0, 0] if split == "train" else [3, 4]
            trials = [0, 1, 1, 0, 0, 0, 2] if split == "train" else [0, 0]
            days = np.repeat(range(4), len(blocks))
            g["day_idx"], g["block"], g["trial_num"] = days, blocks * 4, trials * 4
            g["day"] = [json.dumps([2024, 1, int(d + 1)]) for d in days]
            g["sentence"] = ["go" if i % 2 else "see" for i in range(len(days))]
            offsets = np.r_[0, (np.arange(len(days)) % 4 + 29).cumsum()]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(offsets[-1], channels)).astype("f4")


@pytest.mark.parametrize("backbone", ctc.BACKBONES)
@pytest.mark.parametrize("dataset", ctc.DATASETS)
def test_historical_train_resume_and_factorial(tmp_path, monkeypatch, miniature, backbone, dataset):
    path, out, results = tmp_path / "cache.h5", tmp_path / "train", tmp_path / "eval"
    make_cache(path, dataset)
    args = trainer.parser().parse_args([
        "--cache", str(path), "--backbone", backbone, "--out", str(out), "--init", "none",
        "--pretrain-max-day", "1", "--epochs", "2", "--eval-every", "1",
        "--batch-size", "5", "--device", "cpu", "--val-only"])
    with monkeypatch.context() as patch:
        for name in ("reference", "spikes"):
            original = getattr(fd.CacheSplit, name)
            def historical_only(self, i, get=original):
                assert self.days[i] in (0, 1)
                return get(self, i)
            patch.setattr(fd.CacheSplit, name, historical_only)
        summary = trainer.run(args)
        original = torch.load(out / "LAST.pt", weights_only=True)
        assert summary["n_train"] == 14 and summary["val"]["trials"] == 4
        assert summary["future_days"] == [2, 3]
        args.out = tmp_path / "resumed"
        with monkeypatch.context() as interrupt:
            def stop_after_last(*_):
                raise InterruptedError
            interrupt.setattr(trainer, "write_history", stop_after_last)
            with pytest.raises(InterruptedError):
                trainer.run(args)
        metadata = json.loads((args.out / "run.json").read_text())
        metadata["versions"] = {"torch": "older.patch"}
        fd.write_json(args.out / "run.json", metadata)
        args.resume = True
        assert trainer.run(args) == summary
        resumed = torch.load(args.out / "LAST.pt", weights_only=True)
        assert original["history"] == resumed["history"]
        assert all(torch.equal(v, resumed["model"][k]) for k, v in original["model"].items())
        assert (args.out / "log.jsonl").read_text() == (out / "log.jsonl").read_text()
        args.pretrain_max_day = 0
        with pytest.raises(ValueError, match="Resume"):
            trainer.run(args)

    # Exercise all arms in the main factorial. Two candidate rates keep the historical pilot small.
    monkeypatch.setattr(bench.shared, "LR_GRID", (1e-3, 3e-3))
    opts = bench.parser().parse_args([
        "--cache", str(path), "--checkpoint", str(out / "BEST.pt"), "--out", str(results),
        "--regimes", "supervised", "unsup_reset", "unsup_carry", "--unsup-shuffle-control",
        "--tune-lr-on-past", "--run-polar", "--device", "cpu", "--val-only", "--batch-size", "3",
        "--adapt-epochs", "1", "--confidence", "-10", "--budgets", "2", "--seeds", "7", "--n-boot", "32"])
    pooled = bench.run(opts)
    supervised = {r["method"] for r in pooled if r["k"] == "2"}
    assert supervised == set(ctc.CONDITIONS)
    assert all(r["per"] == r["edits"] / r["phonemes"] for r in pooled)
    assert {r["method"] for r in pooled} >= {"affine_unsup_reset", "affine_unsup_carry_shuffled"}
    pilot = json.loads((results / "past_lr.json").read_text())
    assert pilot["days"] == [1] and set(pilot["selected"]) == supervised - set(bench.NO_OPTIMIZER)
    report = json.loads((results / "paired_comparisons.json").read_text())
    assert any({r["candidate"], r["baseline"]} == {"ortho4x128", "ortho4x128_shuffled"} for r in report)
    assert any(r["regime"] == "polar" and r["candidate"] == "polar_u" and r["baseline"] == "affine" for r in report)
    assert any(r["regime"] == "carry_vs_reset" and r["arm"] == "affine" for r in report)
    assert all(r["day_ids"] == [2, 3] and r["exact_sign_flip"] and r["sign_flip_patterns"] == 4
               and "sign_flip_p" in r["per"] for r in report)
    sessions = list(csv.DictReader((results / "per_session.csv").read_text().splitlines()))
    aff = [r for r in sessions if r["method"] == "affine"]
    assert len(aff) == 2 and all(float(r["calibration_minutes"]) > 0 for r in aff)
    polar = json.loads((results / "polar_per.json").read_text())
    assert len(polar) == 10  # 2 days x (supervised + 2 online regimes x paired/shuffled)
    for item in polar:
        assert set(item["scores"]) == {"affine", "zero_shot", "polar_u", "polar_p", "block_so"}
        row = next(r for r in sessions if r["method"] == item["method"] and int(r["day"]) == item["day"])
        assert item["scores"]["affine"]["per"] == float(row["per"])
        assert item["geometry"]["det_u"] in (-1., 1.)
        artifact = torch.load(item["file"], weights_only=True)
        assert artifact["scoring_ids"] == item["trial_ids"]
    with h5py.File(path) as f:
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        for regime in ("unsup_carry", "unsup_reset"):
            selection = json.loads((results / f"affine_{regime}_shuffled/k0/s7/selections.json").read_text())
            for d in (2, 3):
                ids, _ = fd.calibration_pool(train, val, d)
                audit = selection[str(d)]
                assert audit["observed_train_ids"] == ids
                assert all(i != j and i in ids and j in ids for i, j in audit["neural_and_pseudo_ids"])
        audit = json.loads((results / "prev_session_zero_shot/k2/s7/selections.json").read_text())
        assert audit["2"]["observed_train_ids"] == fd.calibration_pool(train, val, 1)[0]


@pytest.mark.parametrize("dataset,full_bit,full_gru", [
    ("brandman_2024_text", 7915689, 10260009), ("willett_2023_text", 7421609, 8687145)])
@pytest.mark.parametrize("backbone", ctc.BACKBONES)
def test_production_parameter_counts_and_gradients(dataset, full_bit, full_gru, backbone):
    m = ctc.CTCRecal(backbone, dataset)
    c = m.in_channels
    expected = {key: full_bit if backbone == "bit_phoneme_ctc" else full_gru for key in ctc.FINETUNES}
    expected.update(zero_shot=0, closed_form_shift_scale=0, shift_scale=2*c, affine=c*c+c,
                    lowrank_affine=65*c, block_affine4x128=129*c, so512=c*c, shift_scale_so512=c*c+2*c)
    for suffix in ("", "_shuffled", "_seq"):
        expected["ortho4x128" + suffix] = 128*c
        expected["shift_scale_ortho4x128" + suffix] = 130*c
    assert set(expected) == set(ctc.CONDITIONS)
    for arm, count in expected.items():
        m.configure(arm)
        assert m.trainable_count() == count
    m.configure("affine")
    xs = [torch.randn(31, c), torch.randn(51, c)]
    alone = m.greedy(xs[:1])[0]
    batched = m.greedy(xs)[0]
    assert alone[0] == batched[0]
    assert alone[1] == pytest.approx(batched[1], abs=0.003)
    before = {k: p.detach().clone() for k, p in m.decoder.named_parameters()}
    loss, n = ctc.train_batch(m, bench.shared.optimizer_for(m, 0.001), xs, [[1, 2], [3, 4]])
    assert np.isfinite(loss) and n == 4 and m.pre_adapter.delta_weight.abs().sum() > 0
    assert all(torch.equal(before[k], p) for k, p in m.decoder.named_parameters())


def test_confidence_and_exact_per():
    path = [1, 1, 0, 1, 2, 0, 2]
    logp = torch.full((2, 7, 3), -8.)
    for i, token in enumerate(path):
        logp[0, i, token] = -0.1*(i+1)
    logp[1, :, 0] = 0
    (ids, confidence), blank = ctc.greedy_confidence(logp, torch.tensor([6, 4]))
    assert ids == [1, 1, 2] and confidence == pytest.approx((-0.1-0.2-0.4-0.5) / 4)
    assert blank == ([], -float("inf"))
    assert ctc.metrics([dict(ref="AH SIL", hyp="AH AH SIL"), dict(ref="B", hyp="")]) == dict(
        edits=2, phonemes=3, trials=2, per=2/3)


def test_t12_native_array_energy():
    indices = bench.array_channel_groups(256)
    sup, inf = list(range(32, 96)), [*range(32), *range(96, 128)]
    for row, electrodes in zip(indices.tolist(), (sup, inf)):
        assert row == electrodes + [i + 128 for i in electrodes]
    for pair, expected in (((32, 95), 1.), ((0, 32), 0.5)):
        a = np.eye(256)
        a[np.ix_(pair, pair)] = [[0., -1.], [1., 0.]]
        maps, audit = bench.polar_factors(a)
        assert np.allclose(maps["orthogonal"] @ maps["symmetric"], a)
        assert audit["delta_block_diagonal_energy_fraction"] == pytest.approx(expected)
        assert audit["chance_block_diagonal_fraction"] == 0.5


def test_cli_lock_before_file_access(tmp_path):
    common = ["--cache", "absent", "--out", str(tmp_path), "--val-only", "--split", "test"]
    with pytest.raises(ValueError, match="--allow-test"):
        trainer.run(trainer.parser().parse_args(common + ["--backbone", "gru_phoneme_ctc"]))
    with pytest.raises(ValueError, match="--allow-test"):
        bench.run(bench.parser().parse_args(common + ["--checkpoint", "absent"]))


@pytest.mark.parametrize("regime", ["unsup_reset", "unsup_carry"])
def test_reference_reads_after_last_update_and_carry(tmp_path, miniature, monkeypatch, regime):
    ds = "willett_2023_text"
    path = tmp_path / "cache.h5"
    make_cache(path, ds)
    model = ctc.CTCRecal("gru_phoneme_ctc", ds)
    with torch.no_grad():
        model.decoder.head.bias[1] += 2  # Deterministically exercise accepted nonblank updates.
    state = dict(model={k: v.clone() for k, v in model.decoder.state_dict().items()})
    events, initial_values = [], []
    greedy, step, read = model.greedy, ctc.train_batch, fd.CacheSplit.reference
    def capture(trials):
        initial_values.append(model.pre_adapter.bias.detach().abs().sum().item())
        return greedy(trials)
    def train_step(*args):
        events.append("update")
        return step(*args)
    def reference(self, i):
        assert self.group.name == "/val"
        events.append("reference")
        return read(self, i)
    monkeypatch.setattr(model, "greedy", capture)
    monkeypatch.setattr(ctc, "train_batch", train_step)
    monkeypatch.setattr(fd.CacheSplit, "reference", reference)
    with h5py.File(path) as f:
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        pools = {d: fd.calibration_pool(train, val, d) for d in (2, 3)}
        opts = SimpleNamespace(out=tmp_path, split="val", batch_size=8, confidence=-10)
        bench.trajectory(model, state, train, val, ctc.PhonemeTargets(), pools, "shift_scale",
                         regime, "0", 3, .003, opts)
    assert events == ["update", "update", *(["reference"] * 4)]
    assert initial_values[0] == 0 and initial_values[1] > 0
    assert (initial_values[2] > 0) == (regime == "unsup_carry")


@pytest.mark.parametrize("dataset", ctc.DATASETS)
def test_bit_core_transfer_and_vocabulary(tmp_path, miniature, dataset):
    init = tmp_path / "BEST_core"
    init.mkdir()
    source = ctc.CTCRecal("bit_phoneme_ctc", dataset)
    core = {k: v for k, v in source.decoder.encoder.state_dict().items() if not k.startswith("embedder.read_in.")}
    torch.save(core, init / "encoder.bin")
    model = ctc.CTCRecal("bit_phoneme_ctc", dataset, init)
    assert model.decoder.init_report["loaded"] == len(core)
    assert all(torch.equal(model.decoder.encoder.state_dict()[k], v) for k, v in core.items())
    assert len(model.decoder.encoder.embedder.read_in.embed_dict) == 1
    assert ctc.PhonemeTargets().tokenizer.decode([15, 25, 40]) == "G OW SIL"
    assert trainer.init_provenance(init)["scope"] == "external_core_chronology_unverified"
    assert trainer.init_provenance(None)["scope"] == "past_only_from_scratch"


def test_budget_availability_and_random_selection(tmp_path, miniature):
    path = tmp_path / "cache.h5"
    make_cache(path, "willett_2023_text")
    args = trainer.parser().parse_args(["--cache", str(path), "--backbone", "gru_phoneme_ctc",
                                         "--out", str(tmp_path / "train"), "--pretrain-max-day", "1",
                                         "--epochs", "1", "--val-only", "--device", "cpu"])
    trainer.run(args)
    out = tmp_path / "eval"
    opts = bench.parser().parse_args([
        "--cache", str(path), "--checkpoint", str(args.out / "BEST.pt"), "--out", str(out),
        "--conditions", "zero_shot", "shift_scale", "--selection-mode", "random", "--regimes", "supervised",
        "--lr-map", '{"shift_scale":0.003}', "--adapt-epochs", "1", "--seeds", "11", "--val-only",
        "--device", "cpu", "--n-boot", "4"])
    rows = bench.run(opts)
    assert {r["k"] for r in rows if r["method"] == "shift_scale"} == {"0", "5", "all"}
    assert {r["k"] for r in rows if r["method"] == "zero_shot"} == set(opts.budgets)
    assert all(r["calibration_minutes"] == 0 for r in rows if r["method"] == "zero_shot" or r["k"] == "0")
    with h5py.File(path) as f:
        tr, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        for k in opts.budgets:
            audit = json.loads((out / f"shift_scale/k{k}/s11/selections.json").read_text())
            for day in (2, 3):
                earlier, _ = fd.calibration_pool(tr, val, day)
                selected = fd.select_budget(earlier, k, 11, day, "random")
                if selected is None:
                    assert audit[str(day)]["status"] == "insufficient_budget"
                else:
                    assert audit[str(day)]["observed_train_ids"] == selected
    assert json.loads((out / "past_lr.json").read_text())["selected"] == {"shift_scale": 0.003}


@pytest.mark.parametrize("condition", bench.shared.SEQUENTIAL_INPUT_ARMS)
def test_only_fitted_input_carries_to_next_ctc_session(tmp_path, miniature, monkeypatch, condition):
    path = tmp_path / "cache.h5"
    dataset = "willett_2023_text"
    make_cache(path, dataset)
    model = ctc.CTCRecal("gru_phoneme_ctc", dataset)
    base = {k: v.clone() for k, v in model.decoder.state_dict().items()}
    snapshots = []
    original = bench.fit_supervised

    def capture(m, train, targets, ids, lr, seed, day, args):
        def weights():
            return {k: v.detach().clone() for k, v in m.pre_adapter.named_parameters()}
        before = weights()
        steps = original(m, train, targets, ids, lr, seed, day, args)
        snapshots.append((before, weights()))
        return steps

    monkeypatch.setattr(bench, "fit_supervised", capture)
    opts = SimpleNamespace(out=tmp_path, split="val", selection_mode="prefix", adapt_epochs=1, batch_size=2)
    with h5py.File(path) as h5:
        train, val = fd.CacheSplit(h5, "train"), fd.CacheSplit(h5, "val")
        pools = {d: fd.calibration_pool(train, val, d) for d in (2, 3)}
        for seed in (5, 6):
            bench.trajectory(model, {"model": base}, train, val, ctc.PhonemeTargets(), pools,
                             condition, "supervised", "2", seed, .003, opts)
    for first, second in (snapshots[:2], snapshots[2:]):
        for name, start in first[0].items():
            assert not start.count_nonzero() and first[1][name].count_nonzero()
            assert torch.equal(first[1][name], second[0][name])
    assert all(torch.equal(v, base[k]) for k, v in model.decoder.state_dict().items())

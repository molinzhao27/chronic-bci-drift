"""Offline CPU checks of the model, cache lock, and real CLI training/benchmark entry points."""
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("transformers")
from tokenizers import Tokenizer, models
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast

import analyze_stage2_predictions
import eval_fettuccine_recal as bench
import train_fettuccine_whisper as train_cli
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import AdamWTwoStage, CONDITIONS, LATENT_ARMS, Decode, FettuccineWhisper, InputRecalibration, NeuralAdapter
from bit_experiments.paper_metrics import load_predictions_csv


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def backbone():
    cfg = WhisperConfig(vocab_size=8, d_model=16, encoder_layers=1, decoder_layers=1,
                        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                        decoder_ffn_dim=32, max_source_positions=32, max_target_positions=16,
                        pad_token_id=3, eos_token_id=3, bos_token_id=4, decoder_start_token_id=4,
                        suppress_tokens=[], begin_suppress_tokens=[3])
    return WhisperForConditionalGeneration(cfg)


def small(in_channels=512):
    return FettuccineWhisper(backbone(), widths=(16, 12, 8, 4), in_channels=in_channels)


def make_cache(path, dataset="brandman_2024_text", in_channels=512):
    rng = np.random.default_rng(12)
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = dataset
        if dataset == "willett_2023_text":
            f.attrs["meta_json"] = json.dumps({"zscore_day": True})
        for name, days, blocks in (("train", [0, 0, 1, 1, 1, 2, 2], [0, 0, 2, 0, 1, 0, 5]),
                                  ("val", [2, 0, 1], [4, 1, 2])):
            g = f.create_group(name)
            g["day_idx"], g["block"] = days, blocks
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            g["sentence"] = ["ab"] * len(days)
            g["offsets"] = np.arange(len(days) + 1) * 17
            spikes = rng.normal(size=(17 * len(days), in_channels)).astype("f4")
            if dataset == "willett_2023_text":
                for day in set(days):
                    rows = np.repeat(np.asarray(days) == day, 17)
                    spikes[rows] = (spikes[rows] - spikes[rows].mean(0)) / spikes[rows].std(0)
                spikes[:, 0] = 0  # Silent channel after z-scoring.
            g["spikes"] = spikes


@pytest.mark.parametrize("length", [97, 150, 301])
def test_unet_shapes_and_size(length):
    adapter = NeuralAdapter(512).eval()
    assert sum(p.numel() for p in adapter.parameters()) == 6_190_528
    assert adapter(torch.randn(2, length, 512)).shape == (2, length, 512)


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("channels", [512, 256])
def test_trainable_parameters_and_updates(condition, channels):
    model = small(channels)
    model.configure(condition)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    x = torch.randn(3, channels)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = model.pre_adapter(x)
    assert torch.equal(x, y) and y.dtype == torch.float32
    lora = {f"whisper.model.encoder.layers.0.self_attn.{proj}.{ab}.weight"
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj") for ab in ("a", "b")}
    if condition in ("fettuccine_finetune", "fettuccine_seq_finetune", "prev_session_zero_shot"):
        assert trainable == lora | {"adapter." + n for n, _ in model.adapter.named_parameters()}
    elif condition == "lora_only":
        assert trainable == lora
    elif condition in ("zero_shot", "closed_form_shift_scale"):
        assert not trainable
        return
    elif condition in LATENT_ARMS:
        expected = {"latent_adapter.skew_raw"}
        if condition == "latent_shift_scale_so":
            expected.update(("latent_adapter.delta_gain", "latent_adapter.bias"))
        if condition == "ortho4x128_plus_latent_so":
            expected.add("pre_adapter.skew_raw")
        assert trainable == expected
        assert model.latent_adapter.skew_raw.shape == (model.whisper.config.d_model,) * 2
    else:
        assert trainable == {"pre_adapter." + n for n, _ in model.pre_adapter.named_parameters()}
        count = sum(p.numel() for p in model.pre_adapter.parameters())
        shift_scale = 2 * channels
        block_weights = (channels // 128) * 128**2
        counts = {"shift_scale": shift_scale, "affine": channels**2 + channels,
                  "ortho4x128": block_weights, "shift_scale_ortho4x128": block_weights + shift_scale,
                  "so512": channels**2, "shift_scale_so512": channels**2 + shift_scale,
                  "lowrank_affine": 2 * channels * 32 + channels, "block_affine4x128": block_weights + channels}
        assert count == counts[condition.removesuffix("_shuffled").removesuffix("_seq")]
        layer = model.pre_adapter
        if condition == "block_affine4x128":
            assert layer.block_delta.shape == (channels // 128, 128, 128)
        if condition == "lowrank_affine":
            assert layer.u.shape == layer.v0.shape == layer.delta_v.shape == (channels, 32)
        if condition == "affine":
            assert layer.delta_weight.shape == (channels, channels)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = bench.optimizer_for(model, 8e-4)
    fd.train_batch(model, optimizer, [torch.randn(31, channels)], [[1, 3]], [4, 5], 1, torch.device("cpu"))
    changed = {n for n, p in model.named_parameters() if not torch.equal(before[n], p)}
    assert changed and changed <= trainable
    if condition in LATENT_ARMS:
        assert changed == trainable
    if condition.endswith("ortho4x128"):
        layer = model.pre_adapter
        with torch.no_grad():
            layer.skew_raw.normal_(0, .08)
            rotations = layer.rotations()
            assert (rotations.mT @ rotations - torch.eye(128)).norm() < 1e-5
            torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(channels // 128))
            # Inspect the actual native-order input/output map with gain/offset neutralized.
            if hasattr(layer, "delta_gain"):
                layer.delta_gain.zero_()
                layer.bias.zero_()
            mat = layer(torch.eye(channels))
            from bit_experiments.fettuccine_whisper import array_channel_groups
            groups = array_channel_groups(channels)
            anatomical_id = torch.empty(channels, dtype=torch.long)
            for idx, grp in enumerate(groups):
                anatomical_id[grp] = idx
            assert not mat[anatomical_id[:, None] != anatomical_id].count_nonzero()
            ix = groups[0]
            torch.testing.assert_close(mat[ix][:, ix], rotations[0].T)
            if channels == 256:
                # Verify T12 physical area-6v layout (superior 32..95, inferior 0..31 + 96..127).
                assert groups[0][:64].tolist() == list(range(32, 96))
                assert groups[1][:64].tolist() == list(range(0, 32)) + list(range(96, 128))


def test_stages_and_padding_invariance():
    model = small()
    optimizer = AdamWTwoStage(model, 40)
    lora = model.whisper.model.encoder.layers[0].self_attn.k_proj.b.weight
    assert not lora.requires_grad
    assert optimizer.set_epoch(0) == pytest.approx(1e-3)
    assert optimizer.set_epoch(34) == pytest.approx(8e-4)
    assert optimizer.set_epoch(35) == pytest.approx(8e-4)
    assert lora.requires_grad
    assert optimizer.set_epoch(39) == pytest.approx(1e-5)
    model.eval()
    short = torch.randn(17, 512)
    a = model.encode([short]).last_hidden_state
    b = model.encode([short, torch.randn(59, 512)]).last_hidden_state
    torch.testing.assert_close(a[0], b[0], atol=2e-6, rtol=1e-5)
    assert model.encode([torch.randn(65, 512)]).last_hidden_state.shape == (1, 32, 16)
    with pytest.raises(ValueError, match="T15 bins"):
        model.encode([torch.empty(0, 512)])


def test_token_confidence_from_raw_lexical_logits():
    model = small().eval()
    trial = torch.randn(23, 512)
    context = model.encode([trial])
    lp = model.whisper(encoder_outputs=context, decoder_input_ids=torch.tensor([[4, 5]])).logits[0, -1].log_softmax(0)
    decoded, = model.greedy([trial], [4, 5], 1)
    assert decoded.tokens == [lp[:3].argmax().item()]
    assert decoded.mean_logprob == pytest.approx(lp[decoded.tokens[0]].item(), abs=1e-6)
    assert not decoded.complete


def test_unsup_reference_isolation_and_gate(tmp_path, monkeypatch):
    path = tmp_path / "data.h5"
    make_cache(path)
    model = small()
    args = SimpleNamespace(batch_size=2, micro_batch_size=2, max_tokens=8, confidence=-1.)
    tokenizer = SimpleNamespace(prefix_tokens=[4, 5], eos_token_id=3)
    # Fixed high/low confidence pair guarantees both acceptance and rejection even with random weights.
    monkeypatch.setattr(FettuccineWhisper, "greedy", lambda self, xs, *args: [Decode([1], p, True)
                        for x, p in zip(xs, [-.9, -1.1])])
    initial = copy.deepcopy(model.state_dict())
    def adapt():
        model.configure("fettuccine_finetune")
        model.load_state_dict(initial)
        model.configure("ortho4x128")
        torch.manual_seed(42)
        with h5py.File(path, "r") as f:
            tr, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
            earlier, score = fd.calibration_pool(tr, val, 1)
            assert earlier == [3, 4] and score == [2]
            used = bench.adapt_online(model, bench.optimizer_for(model, .001), tr.spikes, earlier,
                                      tokenizer, args, torch.device("cpu"))
            assert used.accepted == {3: [1]} and used.training_pairs == [(3, 3)]
        return model.pre_adapter.skew_raw.detach().clone()
    first = adapt()
    with h5py.File(path, "r+") as f:
        for group in ("train", "val"):
            f[group]["sentence"][:] = ["completely changed"] * len(f[group]["sentence"])
    second = adapt()
    assert first.count_nonzero() and torch.equal(first, second)


def test_split_lock_and_budgets(tmp_path):
    path = tmp_path / "t15.h5"
    make_cache(path)
    for module, flags in ((train_cli, []), (bench, ["--checkpoint", "unused"])):
        flags = ["--out", str(tmp_path)] + flags
        assert not module.parser().parse_args(flags).allow_test
        with pytest.raises(ValueError, match="allow-test"):
            module.run(module.parser().parse_args(flags + ["--split", "test"]))
        with pytest.raises(SystemExit):
            module.parser().parse_args(flags + ["--val-only", "--allow-test"])
    with h5py.File(path, "r+") as f:
        f["test"] = f["val"]  # synthetic permission fixture
        with pytest.raises(ValueError, match="allow-test"):
            fd.CacheSplit(f, "test")
        assert fd.CacheSplit(f, "test", allow_test=True).reference(0) == "ab"
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        split = fd.manifest(train, val, heldout_dates=["2024.01.02"])
        assert split["past"] == [0] and split["future"] == [1]
        assert fd.manifest(train, val, pretrain_max_day=0)["future"] == [1, 2]
    pool = list(range(22))
    assert set(fd.select_budget(pool, "5", 43, 1)) <= set(fd.select_budget(pool, "10", 43, 1))
    assert fd.select_budget(pool, "50", 43, 1) is None


def test_t12_manifest_and_silent_channel_moments(tmp_path):
    path = tmp_path / "t12.h5"
    make_cache(path, "willett_2023_text", 256)
    with h5py.File(path) as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        with pytest.raises(ValueError, match="--pretrain-max-day or --heldout-dates"):
            fd.manifest(train, val)
        split = fd.manifest(train, val, pretrain_max_day=0)
        assert split == fd.manifest(train, val, heldout_dates=["2024.01.02", "2024.01.03"])
        layer = InputRecalibration("closed_form_shift_scale", in_channels=256)
        layer.match_moments(fd.channel_moments(train, [3]), fd.channel_moments(train, [0, 1]), 1, shrinkage=0)
        assert layer.bias.shape == layer.delta_gain.shape == (256,)
        assert layer.bias[0] == layer.delta_gain[0] == 0
        assert torch.isfinite(layer(train.spikes(3))).all()


@pytest.mark.parametrize(("condition", "channels"), [("affine", 0), ("so512", -2), ("shift_scale", 255),
                                                     ("ortho4x128", 254), ("block_affine4x128", 64)])
def test_invalid_channel_count(condition, channels):
    with pytest.raises(ValueError, match="channels"):
        InputRecalibration(condition, in_channels=channels)


def test_t12_encode_and_oversized_channel_masks():
    model = small(256)
    model.augment.max_masked_channels = 512
    model.augment.mask_channel_prob = 1
    assert model.encode([torch.randn(17, 256)]).last_hidden_state.shape == (1, 32, 16)
    with pytest.raises(ValueError, match="bins by 256"):
        model.encode([torch.randn(17, 512)])


def save_tiny_backbone(source):
    backbone().save_pretrained(source)
    vocab = {"a": 0, "b": 1, " ": 2, "<|endoftext|>": 3, "<|startoftranscript|>": 4,
             "<|notimestamps|>": 5, "<|translate|>": 6, "<|transcribe|>": 7}
    tok = WhisperTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[])),
                               additional_special_tokens=list(vocab)[4:])
    tok.save_pretrained(source)


def test_clean_geometry_cli_from_disk(tmp_path):
    path, checkpoint = tmp_path / "cache.h5", tmp_path / "BEST.pt"
    make_cache(path)
    with h5py.File(path, "r+") as h:
        # Day 1 has 50 morning trials. Day 2 has one and stays out of all pooled contrasts.
        g = h["train"]
        for key in list(g):
            del g[key]
        days = [0, 0] + [1] * 50 + [2]
        g["day_idx"], g["block"] = days, np.zeros(len(days), dtype=int)
        g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
        g["sentence"] = ["ab"] * len(days)
        g["offsets"] = np.arange(len(days) + 1) * 17
        g["spikes"] = np.random.default_rng(3).normal(size=(17 * len(days), 512)).astype("f4")
        manifest = fd.manifest(fd.CacheSplit(h, "train"), fd.CacheSplit(h, "val"), pretrain_max_day=0)
    save_tiny_backbone(tmp_path / "backbone")
    model, _ = fd.load_model(tmp_path)
    fd.save_checkpoint(checkpoint, dict(epoch=0, manifest=manifest, model=fd.learned_state(model)))
    del model
    script = ROOT / "scripts/eval_clean_geometry_bench.py"
    prev_cache = tmp_path / "prev.pt"

    def run(name, regime, *budgets):
        out = tmp_path / name
        proc = subprocess.run([
            sys.executable, str(script), "--cache", str(path), "--checkpoint", str(checkpoint),
            "--val-only", "--device", "cpu", "--out", str(out), "--regime", regime,
            "--budgets", *budgets, "--steps", "2", "--batch-size", "2", "--micro-batch-size", "2",
            "--prev-epochs", "1", "--prev-states-cache", str(prev_cache), "--max-tokens", "1",
            "--run-polar"], env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                   "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, proc.stderr
        assert "CLEAN_GEOMETRY_BENCH_DONE" in proc.stdout
        meta = json.loads((out / "run.json").read_text())
        assert meta["split"] == "val" and meta["common_days"] == [1] and meta["days"] == [1, 2]
        for key, source in (("script_sha256", script), ("checkpoint_sha256", checkpoint),
                            ("fw_sha256", ROOT / "src/bit_experiments/fettuccine_whisper.py")):
            assert meta[key] == hashlib.sha256(source.read_bytes()).hexdigest()
        results = json.loads((out / "results.json").read_text())
        assert results[0]["wer_conf"] is None and results[0]["steps"] == 0
        return results, proc.stdout

    cold, _ = run("cold", "cold_start", "50")
    assert all(r["steps"] == 2 for r in cold[1:])
    polar = json.loads((tmp_path / "cold/polar_clean_k50.json").read_text())
    assert [d["day"] for d in polar["per_day"]] == [1]
    assert polar["chance_energy"] == 0.25
    warm, _ = run("warm", "warm_start", "0", "5")
    assert all(r["steps"] == 0 for r in warm if r["k"] == "0")
    for r in warm:
        if r["arm"].startswith("semi_"):
            day = r["per_day"]["1"]
            assert (day["teacher_steps"], day["final_steps"], day["optimizer_steps"]) == (1, 1, 2)
    cached, log = run("cached", "warm_start", "5")
    assert "loaded verified prev_states" in log
    assert cached == [r for r in warm if r["arm"] == "baseline_k0" or r["k"] == "5"]


@pytest.mark.parametrize(("subject", "dataset", "channels"), [
    ("t15", "brandman_2024_text", 512), ("t12", "willett_2023_text", 256)])
def test_two_step_pretrain_resume_and_benchmark(tmp_path, monkeypatch, subject, dataset, channels):
    source = tmp_path / "hf"
    save_tiny_backbone(source)
    path = tmp_path / "cache.h5"
    make_cache(path, dataset, channels)
    out = tmp_path / "run"
    args = train_cli.parser().parse_args(["--cache", str(path), "--out", str(out), "--hf-model", str(source),
            "--pretrain-max-day", "0", "--epochs", "2", "--lora-start-epoch", "1", "--max-tokens", "2",
            "--device", "cpu", "--batch-size", "2", "--micro-batch-size", "1"])
    summary = train_cli.run(args)
    for info in (json.loads((out / "run.json").read_text()), json.loads((out / "summary.json").read_text())):
        assert (info["dataset"], info["in_channels"]) == (dataset, channels)
    assert summary["epochs"] == 2 and summary["val"]["trials"] == 1
    assert [json.loads(r)["steps"] for r in (out / "log.jsonl").read_text().splitlines()] == [1, 1]
    assert load_predictions_csv(out / "decodes/val_greedy_real.csv").trial_ids == (1,)
    report = tmp_path / "metrics.json"
    analyze_stage2_predictions.main(["--dataset", subject, "--cache", str(path), "--pred-csv",
                                     str(out / "decodes/val_greedy_real.csv"), "--out-json", str(report)])
    assert json.loads(report.read_text())["overall"]["wer"] == summary["val"]["wer"]
    # Interrupt immediately after the first durable epoch, before the derived log/BEST
    # files are published. Resumption must replay the same second optimizer update.
    uninterrupted = torch.load(out / "LAST.pt", weights_only=True)
    args.out = tmp_path / "interrupted"

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train_cli, "export_best", interrupt)
        with pytest.raises(InterruptedError):
            train_cli.run(args)
    if subject == "t15":
        run_file = args.out / "run.json"
        legacy = json.loads(run_file.read_text())
        del legacy["dataset"], legacy["in_channels"]
        fd.write_json(run_file, legacy)
    args.resume = True
    assert train_cli.run(args) == summary
    resumed = torch.load(args.out / "LAST.pt", weights_only=True)
    assert resumed["history"] == uninterrupted["history"]
    assert all(torch.equal(w, resumed["model"][k]) for k, w in uninterrupted["model"].items())
    assert (args.out / "log.jsonl").read_bytes() == (out / "log.jsonl").read_bytes()
    destination = tmp_path / "results"
    best_file = args.out / "BEST.pt"
    best = torch.load(best_file, weights_only=True)
    assert best["model"]["adapter.down.0.0.weight"].shape == (512, channels, 3)
    opts = bench.parser().parse_args(["--cache", str(path), "--checkpoint", str(best_file),
            "--eval-cohort", "checkpoint", "--val-only",
            "--out", str(destination), "--device", "cpu", "--seeds", "42", "--budgets", "0", "1",
            "--conditions", "fettuccine_finetune", "ortho4x128", "affine", "zero_shot", "closed_form_shift_scale",
            "--lr-map", '{"affine": 0.003, "ortho4x128": 0.001}', "--regimes", "supervised",
            "--adapt-epochs", "5", "--max-tokens", "2", "--n-boot", "100"])
    effective_rates = {}
    real_fit = bench.fit_supervised
    def record_rate(model, tokenizer, train, ids, args, *rest):
        effective_rates[model.condition] = args.lr
        return real_fit(model, tokenizer, train, ids, args, *rest)
    monkeypatch.setattr(bench, "fit_supervised", record_rate)
    pooled = bench.run(opts)
    info = json.loads((destination / "run.json").read_text())
    assert (info["dataset"], info["in_channels"], info["array_blocks"]) == (dataset, channels, channels // 128)
    assert effective_rates == {"fettuccine_finetune": .0008, "affine": .003, "ortho4x128": .001}
    assert len(pooled) == 10 and all(r["trials"] == 2 for r in pooled)
    comparisons = json.loads((destination / "paired_comparisons.json").read_text())
    assert comparisons and all(r["days"] == 2 for r in comparisons)
    for row in comparisons:
        if row["regime"] == "supervised" and row["k"] == "0":
            assert row["wer"]["ci95"] == [0., 0.] and row["wer"]["sign_flip_p"] == 1.
    pred = load_predictions_csv(destination / "ortho4x128/k1/s42/val_greedy_real.csv")
    assert pred.trial_ids == (2, 0)
    curves = json.loads((destination / "finetune_curves.json").read_text())
    assert [(r["day"], r["epoch"]) for r in curves["epochs"]] == [(1, 5), (2, 5)]
    assert curves["oracle_best"] == curves["epochs"]
    import eval_polar_and_raw_drift as polar
    polar_out = tmp_path / "polar"
    polar.run(polar.parser().parse_args(["--parts", "polar", "--val-only", "--out", str(polar_out),
              "--checkpoint", str(best_file), f"--{subject}-cache", str(path), "--max-tokens", "2",
              "--affine", str(destination / "affine/k1/s42/day1.pt")]))
    result, = json.loads((polar_out / "polar_wer.json").read_text())
    assert (result["dataset"], result["in_channels"], result["array_blocks"]) == (dataset, channels, channels // 128)
    assert result["geometry"]["rank"] == channels and result["geometry"]["reconstruction_fro"] < 1e-9
    assert set(result["scores"]) == {"zero_shot", "affine", "orthogonal", "symmetric", "block_so"}
    with (destination / "per_session.csv").open() as f:
        session_rows = list(csv.DictReader(f))
    for name, k in (("zero_shot", "0"), ("affine", "1")):
        expected = next(r for r in session_rows if r["method"] == name and r["k"] == k and r["day"] == "1")
        assert result["scores"][name]["wer"] == float(expected["wer"])


def test_base_architecture_counts_and_positions():
    cfg = WhisperConfig(vocab_size=51864, d_model=512, encoder_layers=6, decoder_layers=6,
                        encoder_ffn_dim=2048, decoder_ffn_dim=2048, encoder_attention_heads=8,
                        decoder_attention_heads=8, max_source_positions=1500, max_target_positions=448)
    with torch.device("meta"):
        model = FettuccineWhisper(WhisperForConditionalGeneration(cfg))
    assert model.whisper.model.encoder.embed_positions.weight.shape == (1500, 512)
    assert sum(p.numel() for p in model.whisper.parameters() if not p.requires_grad) == 72_207_360
    assert sum(p.numel() for p in model.whisper.parameters() if p.requires_grad) == 196_608


def test_paired_uncertainty_uses_physical_days():
    # Two seeds, three different-sized days, +1 word edit on every trial of each day.
    base = [dict(day=d, trial_id=i, ref="one two", hyp="one two") for i, d in enumerate([1, 2, 2, 3])]
    other = [r | {"hyp": "one"} for r in base]
    out = bench.paired_stats({42: other, 43: other}, {42: base, 43: base}, 10_000)
    assert (out["days"], out["trials"], out["seeds"]) == (3, 4, 2)
    assert out["wer"]["ci95"] == [.5, .5] and out["wer"]["pooled_delta"] == .5
    assert out["wer"]["sign_flip_p"] == .25
    with pytest.raises(ValueError, match="Unpaired"):
        bench.paired_stats({42: other[:-1]}, {42: base}, 10)


def test_real_session_mapping_agrees_with_paper2_cohort():
    import csv

    with (ROOT / "tests/fixtures/fettuccine_t15_sessions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["day_idx"]) for r in rows if r["date"] in fd.PAPER_DATES] == list(range(34, 39))
    assert sum(int(r["val_trials"]) for r in rows[34:39]) == 94
    path = ROOT / "results/mechinterp/phase2/drift_workshop_controls/causal_cohort.json"
    cohort = json.loads(path.read_text())
    for r in rows[30:]:
        day = cohort["days"][r["day_idx"]]
        assert (day["n_train"], day["n_eval"], day["n_calibration"]) == (
            int(r["train_trials"]), int(r["val_trials"]), int(r["train_trials_before_first_val_block"]))


@pytest.mark.parametrize("condition", ["fettuccine_finetune", "ortho4x128"])
@pytest.mark.parametrize("regime", ["unsup_reset", "unsup_carry"])
def test_online_session_carry_with_real_greedy_tokens(tmp_path, condition, regime, monkeypatch):
    path = tmp_path / "cache.h5"
    make_cache(path)
    model = small()
    state = fd.learned_state(model)
    tokenizer = SimpleNamespace(prefix_tokens=[4, 5], eos_token_id=3, decode=lambda ids: "a" * len(ids))
    # EOS is suppressed on the first step by the tiny Whisper config. Biasing EOS
    # makes actual greedy decoding terminate on step two for every synthetic trial.
    bias = torch.zeros(8)
    bias[3] = 5
    model.whisper.proj_out.register_forward_hook(lambda module, args, logits: logits + bias)

    snapshots = []
    update = bench.adapt_online

    def tracked_update(model, *args):
        first_param = next(p for p in model.parameters() if p.requires_grad)
        before = first_param.detach().clone()
        accepted = update(model, *args)
        snapshots.append((before, first_param.detach().clone()))
        return accepted

    monkeypatch.setattr(bench, "adapt_online", tracked_update)

    def run(label):
        snapshots.clear()
        opts = SimpleNamespace(out=tmp_path / label, split="val", lr=.001, batch_size=2,
                               micro_batch_size=2, confidence=-20., max_tokens=3)
        with h5py.File(path, "r") as cache:
            train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
            days = {d: fd.calibration_pool(train, val, d) for d in (1, 2)}
            _, sessions = bench.score_sessions(model, state, tokenizer, train, val, days, condition,
                                               regime, "0", 42, opts)
        assert [r["n_adaptation_trials"] for r in sessions] == [2, 1]
        assert all(r["pseudo_label_wer"] is not None for r in sessions)
        assert torch.equal(snapshots[0][1] if regime == "unsup_carry" else snapshots[0][0], snapshots[1][0])
        return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    first = run("first")
    with h5py.File(path, "r+") as f:
        for split in ("train", "val"):
            f[split]["sentence"][:] = ["other reference"] * len(f[split]["sentence"])
    again = run("again")
    assert all(torch.equal(w, again[k]) for k, w in first.items())
    if condition == "fettuccine_finetune":
        assert any(not torch.equal(w, state[k]) for k, w in first.items())
    else:
        assert first["pre_adapter.skew_raw"].count_nonzero()


def test_load_actual_legacy_serialization(tmp_path):
    # Exported with git show 0b58363:{fettuccine_data.py,fettuccine_whisper.py}, four two-channel widths.
    state = torch.load(ROOT / "tests/fixtures/fettuccine_0b58363_tiny.pt", weights_only=True)
    model = FettuccineWhisper(backbone(), widths=(2, 2, 2, 2))
    path = tmp_path / "cache.h5"
    make_cache(path)
    with h5py.File(path) as cache:
        fd.verify_manifest(fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val"), state["manifest"])
    for arm in CONDITIONS:
        model.configure(arm)
        fd.restore(model, state["model"])
        actual = fd.learned_state(model)
        assert actual.keys() == state["model"].keys()
        assert all(torch.equal(actual[k], v) for k, v in state["model"].items())


@pytest.mark.parametrize("condition", CONDITIONS)
def test_adaptation_augment_toggle(condition):
    model = small()
    for mode in ("off", "on", "auto"):
        model.configure(condition, adapt_augment=mode)
        model.train()
        assert model.augment.training == (
            mode == "on" or (mode == "auto" and condition not in ("zero_shot", "closed_form_shift_scale"))
        )
        x = torch.randn(2, 10, 512)
        if not model.augment.training:
            assert torch.equal(model.augment(x), model.augment(x))
        model.eval()
        assert not model.augment.training


@pytest.mark.parametrize("channels", [512, 256])
def test_wire_shuffle_and_full_rotation(channels):
    layer = InputRecalibration("ortho4x128_shuffled", 23, channels)
    order = layer.order.reshape(channels // 128, 128)
    assert torch.equal(order[:, :64] + channels // 2, order[:, 64:])
    assert len(order.flatten().unique()) == channels
    assert torch.equal(layer.order, InputRecalibration("shift_scale_ortho4x128_shuffled", 23, channels).order)
    assert not torch.equal(layer.order, InputRecalibration("ortho4x128_shuffled", 24, channels).order)
    with torch.no_grad():
        for layer in (layer, InputRecalibration("so512", in_channels=channels)):
            layer.skew_raw.normal_(0, .04)
            a = layer(torch.eye(channels))
            assert torch.linalg.norm(a.double().T @ a.double() - torch.eye(channels)) < 1e-5
            assert torch.linalg.slogdet(a).sign == 1
            if hasattr(layer, "order"):
                groups = layer.inverse // 128
                assert not a[groups[:, None] != groups].count_nonzero()


def test_closed_form_moments_and_shrinkage(tmp_path):
    layer = InputRecalibration("closed_form_shift_scale")
    source = torch.tensor([-1., 0., 1.]).reshape(3, 1).repeat(1, 512)
    source = source * torch.linspace(1., 2., 512) + 2
    stats = source.mean(0), source.std(0, unbiased=False)
    target = torch.zeros(512), torch.ones(512)
    layer.match_moments(stats, target, 3, 0.)
    y = layer(source)
    torch.testing.assert_close(y.mean(0), target[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(y.std(0, unbiased=False), target[1])
    layer.match_moments((stats[0], torch.zeros(512)), target, 1)
    assert layer.delta_gain.abs().max() < .1
    layer.match_moments(stats, target, 0)
    torch.testing.assert_close(layer(source), source)
    path = tmp_path / "cache.h5"
    make_cache(path)
    with h5py.File(path) as f:
        train = fd.CacheSplit(f, "train")
        historical = torch.cat([train.spikes(i) for i in [1, 2]])
        mu, sd = fd.channel_moments(train, [1, 2])
        torch.testing.assert_close(mu, historical.mean(0))
        torch.testing.assert_close(sd, historical.std(0, unbiased=False))


def test_prefix_uses_physical_trial_order_and_random_subsets(tmp_path):
    path = tmp_path / "cache.h5"
    make_cache(path)
    with h5py.File(path, "r+") as f:
        f["train/block"][2:5] = [0, 0, 0]
        f["train/trial_num"] = [1, 2, 9, 5, 2, 1, 2]
        pool, _ = fd.calibration_pool(fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val"), 1)
        assert pool == [4, 3, 2]
        for seed in (42, 43):
            assert fd.select_budget(pool, "2", seed, 1) == [4, 3]
        pool = list(range(40))
        five = fd.select_budget(pool, "5", 42, 1, "random")
        assert five != pool[:5] and set(five) <= set(fd.select_budget(pool, "10", 42, 1, "random"))


def test_cohorts_and_common_budget_sign_flips():
    with (ROOT / "tests/fixtures/fettuccine_t15_sessions.csv").open() as f:
        fixture = list(csv.DictReader(f))
    split = dict(past=list(range(34)), dates={r["day_idx"]: r["date"] for r in fixture})
    cohorts = {c: set(fd.cohort_days(split, c)) for c in ("all_future", "fettuccine5", "tail2025")}
    assert [len(c) for c in cohorts.values()] == [11, 5, 6]
    common = {int(r["day_idx"]) for r in fixture[34:] if int(r["train_trials_before_first_val_block"]) >= 20}
    assert common == cohorts["all_future"] - {41}
    ref = [dict(day=d, trial_id=d, ref="a", hyp="a") for d in sorted(cohorts["all_future"])]
    arms = {c: {42: ref} for c in CONDITIONS}
    arms["shift_scale_ortho4x128"] = {42: [r | {"hyp": "b"} for r in ref]}
    comparisons = []
    bench.report_runs(arms, cohorts, common, "supervised", "5", SimpleNamespace(n_boot=10), [], comparisons)
    anchor = [r for r in comparisons if r["candidate"] == "shift_scale_ortho4x128" and r["cohort"] == "all_future"]
    assert {r["baseline"] for r in anchor} == set(CONDITIONS) - {"shift_scale_ortho4x128", "shift_scale_ortho4x128_seq"}
    for row in anchor:
        n = 10 if row["day_scope"] == "common_budgets" else 11
        assert row["days"] == n and row["sign_flip_patterns"] == 2**n
        assert row["wer"]["sign_flip_p"] == 2 / 2**n


def test_prev_and_sequential_use_earlier_sessions(tmp_path, monkeypatch):
    path = tmp_path / "cache.h5"
    make_cache(path)
    model = small()
    state = fd.learned_state(model)
    logs = []
    def fit(m, tokenizer, train, ids, args, seed, day, device, on_epoch):
        p = m.adapter.project.weight
        logs.append((day, list(ids), torch.equal(p, state["adapter.project.weight"])))
        with torch.no_grad():
            p.add_(1)
    monkeypatch.setattr(bench, "fit_supervised", fit)
    opts = SimpleNamespace(out=tmp_path, split="val", selection_mode="prefix", micro_batch_size=1, max_tokens=2)
    tok = SimpleNamespace(prefix_tokens=[4, 5], decode=lambda ids: "a")
    with h5py.File(path) as f:
        tr, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        pools = {d: fd.calibration_pool(tr, val, d) for d in (1, 2)}
        for arm in ("prev_session_zero_shot", "fettuccine_seq_finetune"):
            bench.score_sessions(model, state, tok, tr, val, pools, arm, "supervised", "1", 42, opts)
    assert logs == [(0, [0, 1], True), (1, [3, 4], True), (1, [3], True), (2, [5], False)]


def test_unsup_shuffle_pairs_are_causal_and_deranged(monkeypatch):
    model = small()
    opts = SimpleNamespace(batch_size=3, micro_batch_size=2, shuffle=True, shuffle_seed=73, max_tokens=2,
                           confidence=-1.)
    monkeypatch.setattr(model, "greedy", lambda xs, *args: [Decode([int(x.item())], 0., True) for x in xs])
    actual = []
    monkeypatch.setattr(fd, "train_batch", lambda m, opt, xs, ys, *a: actual.extend(
        (int(x.item()), y[0]) for x, y in zip(xs, ys)))
    result = bench.adapt_online(model, None, torch.tensor, list(range(7)),
                                SimpleNamespace(prefix_tokens=[], eos_token_id=9), opts, torch.device("cpu"))
    assert result.training_pairs == actual
    assert all(x != label and x <= (label // 3 + 1) * 3 - 1 for x, label in actual)
    assert list(result.accepted) == list(range(7))


def test_lr_tuning_only_uses_historical_days(tmp_path, monkeypatch):
    past = list(range(5))
    def pool(train, val, day):
        assert day in past
        return list(range(6)), [day]
    monkeypatch.setattr(fd, "calibration_pool", pool)
    calls = []
    def score(model, state, tok, train, val, pools, arm, regime, k, seed, args):
        calls.append((args.lr, arm, list(pools), k, args.split))
        hyp = "correct" if args.lr == .003 else "wrong"
        return [dict(ref="correct", hyp=hyp)], []
    monkeypatch.setattr(bench, "score_sessions", score)
    opts = SimpleNamespace(conditions=["affine", "zero_shot", "lora_only"], out=tmp_path, seeds=[42])
    assert bench.tune_rates(None, None, None, None, None, past, opts) == {"affine": .003, "lora_only": .003}
    assert len(calls) == 10 and all(c[2:] == ([2, 3, 4], "5", "val") for c in calls)
    assert {c[0] for c in calls} == set(bench.LR_GRID)


@pytest.mark.parametrize("regime", ["unsup_reset", "unsup_carry"])
def test_calibration_reference_reads_follow_last_online_update(tmp_path, monkeypatch, regime):
    path = tmp_path / "cache.h5"
    make_cache(path)
    model = small()
    state = fd.learned_state(model)
    token = SimpleNamespace(prefix_tokens=[4, 5], eos_token_id=3, decode=lambda ids: "a")
    opts = SimpleNamespace(out=tmp_path, split="val", lr=.001, batch_size=2, micro_batch_size=1,
                           max_tokens=2, confidence=-1.)
    monkeypatch.setattr(model, "greedy", lambda xs, *a: [Decode([1], 0., True) for _ in xs])
    updates = []
    def step(*args):
        updates.append(len(args[2]))
    monkeypatch.setattr(fd, "train_batch", step)
    with h5py.File(path) as f:
        tr, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        def reference(i):
            assert updates == [2, 1]
            return "a"
        monkeypatch.setattr(tr, "reference", reference)
        pools = {d: fd.calibration_pool(tr, val, d) for d in (1, 2)}
        _, sessions = bench.score_sessions(model, state, token, tr, val, pools, "shift_scale", regime, "0", 42, opts)
    assert [r["pseudo_label_wer"] for r in sessions] == [0., 0.]
    assert [r["n_accepted"] for r in sessions] == [2, 1]
    assert [r["calibration_minutes"] for r in sessions] == pytest.approx([34/3000, 17/3000])


@pytest.mark.parametrize("condition", bench.SEQUENTIAL_INPUT_ARMS)
def test_only_fitted_input_carries_to_next_whisper_session(tmp_path, monkeypatch, condition):
    path = tmp_path / "cache.h5"
    make_cache(path)
    model = small()
    base = fd.learned_state(model)
    backbone = {k: v.clone() for k, v in model.state_dict().items()}
    snapshots = []

    def fit(m, tokenizer, train, ids, args, seed, day, device, on_epoch):
        assert len(ids) == 1 and train.days[ids[0]] == day
        params = dict(m.pre_adapter.named_parameters())
        assert {id(p) for p in params.values()} == {id(p) for p in m.parameters() if p.requires_grad}
        snapshots.append({k: p.detach().clone() for k, p in params.items()})
        with torch.no_grad():
            for p in params.values():
                p.flatten()[1].add_(1)

    monkeypatch.setattr(bench, "fit_supervised", fit)
    opts = SimpleNamespace(out=tmp_path, split="val", selection_mode="prefix", micro_batch_size=1, max_tokens=2)
    tok = SimpleNamespace(prefix_tokens=[4, 5], decode=lambda ids: "a")
    with h5py.File(path) as h5:
        train, val = fd.CacheSplit(h5, "train"), fd.CacheSplit(h5, "val")
        pools = {d: fd.calibration_pool(train, val, d) for d in (1, 2)}
        for seed in (5, 6):
            bench.score_sessions(model, base, tok, train, val, pools, condition, "supervised", "1", seed, opts)
    for first, second in (snapshots[:2], snapshots[2:]):
        for name, initial in first.items():
            assert not initial.count_nonzero()
            assert second[name].count_nonzero() == 1 and second[name].flatten()[1] == 1
    assert all(torch.equal(model.state_dict()[k], v) for k, v in backbone.items())

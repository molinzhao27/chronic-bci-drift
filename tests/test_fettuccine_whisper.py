"""Offline CPU checks of the model, cache lock, and real CLI training/benchmark entry points."""
import copy
import json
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
from bit_experiments.fettuccine_whisper import AdamWTwoStage, CONDITIONS, Decode, FettuccineWhisper, NeuralAdapter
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


def small():
    return FettuccineWhisper(backbone(), widths=(16, 12, 8, 4))


def make_cache(path):
    rng = np.random.default_rng(12)
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for name, days, blocks in (("train", [0, 0, 1, 1, 1, 2, 2], [0, 0, 2, 0, 1, 0, 5]),
                                  ("val", [2, 0, 1], [4, 1, 2])):
            g = f.create_group(name)
            g["day_idx"], g["block"] = days, blocks
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            g["sentence"] = ["ab"] * len(days)
            g["offsets"] = np.arange(len(days) + 1) * 17
            g["spikes"] = rng.normal(size=(17 * len(days), 512)).astype("f4")


@pytest.mark.parametrize("length", [97, 150, 301])
def test_unet_shapes_and_size(length):
    adapter = NeuralAdapter(512).eval()
    assert sum(p.numel() for p in adapter.parameters()) == 6_190_528
    assert adapter(torch.randn(2, length, 512)).shape == (2, length, 512)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_trainable_parameters_and_updates(condition):
    model = small()
    model.configure(condition)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if condition == "fettuccine_finetune":
        lora = {f"whisper.model.encoder.layers.0.self_attn.{proj}.{ab}.weight"
                for proj in ("q_proj", "k_proj", "v_proj", "out_proj") for ab in ("a", "b")}
        assert trainable == lora | {"adapter." + n for n, _ in model.adapter.named_parameters()}
    else:
        assert trainable == {"pre_adapter." + n for n, _ in model.pre_adapter.named_parameters()}
        count = sum(p.numel() for p in model.pre_adapter.parameters())
        assert count == {"shift_scale": 1024, "affine": 262656, "ortho4x128": 65536,
                         "shift_scale_ortho4x128": 66560}[condition]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = bench.optimizer_for(model, 8e-4)
    fd.train_batch(model, optimizer, [torch.randn(31, 512)], [[1, 3]], [4, 5], 1, torch.device("cpu"))
    changed = {n for n, p in model.named_parameters() if not torch.equal(before[n], p)}
    assert changed and changed <= trainable
    if condition.endswith("ortho4x128"):
        layer = model.pre_adapter
        with torch.no_grad():
            layer.skew_raw.normal_(0, .08)
            rotations = layer.rotations()
            assert (rotations.mT @ rotations - torch.eye(128)).norm() < 1e-5
            torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(4))
            # Inspect the actual native-order input/output map with gain/offset neutralized.
            if hasattr(layer, "delta_gain"):
                layer.delta_gain.zero_()
                layer.bias.zero_()
            mat = layer(torch.eye(512))
            anatomical_id = (torch.arange(512) % 256) // 64
            assert not mat[anatomical_id[:, None] != anatomical_id].count_nonzero()
            ix = torch.cat((torch.arange(64), torch.arange(256, 320)))
            torch.testing.assert_close(mat[ix][:, ix], rotations[0].T)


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
            assert used == [3]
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


def test_two_step_pretrain_resume_and_benchmark(tmp_path, monkeypatch):
    source = tmp_path / "hf"
    backbone().save_pretrained(source)
    vocab = {"a": 0, "b": 1, " ": 2, "<|endoftext|>": 3, "<|startoftranscript|>": 4,
             "<|notimestamps|>": 5, "<|translate|>": 6, "<|transcribe|>": 7}
    tok = WhisperTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[])),
                               additional_special_tokens=list(vocab)[4:])
    tok.save_pretrained(source)
    path = tmp_path / "cache.h5"
    make_cache(path)
    out = tmp_path / "run"
    args = train_cli.parser().parse_args(["--cache", str(path), "--out", str(out), "--hf-model", str(source),
            "--pretrain-max-day", "0", "--epochs", "2", "--lora-start-epoch", "1", "--max-tokens", "2",
            "--device", "cpu", "--batch-size", "2", "--micro-batch-size", "1"])
    summary = train_cli.run(args)
    assert summary["epochs"] == 2 and summary["val"]["trials"] == 1
    assert [json.loads(r)["steps"] for r in (out / "log.jsonl").read_text().splitlines()] == [1, 1]
    assert load_predictions_csv(out / "decodes/val_greedy_real.csv").trial_ids == (1,)
    report = tmp_path / "metrics.json"
    analyze_stage2_predictions.main(["--dataset", "t15", "--cache", str(path), "--pred-csv",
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
    args.resume = True
    assert train_cli.run(args) == summary
    resumed = torch.load(args.out / "LAST.pt", weights_only=True)
    assert resumed["history"] == uninterrupted["history"]
    assert all(torch.equal(w, resumed["model"][k]) for k, w in uninterrupted["model"].items())
    assert (args.out / "log.jsonl").read_bytes() == (out / "log.jsonl").read_bytes()
    destination = tmp_path / "results"
    opts = bench.parser().parse_args(["--cache", str(path), "--checkpoint", str(out / "BEST.pt"),
            "--out", str(destination), "--device", "cpu", "--seeds", "42", "--budgets", "0", "1",
            "--adapt-epochs", "1", "--max-tokens", "2", "--n-boot", "100"])
    pooled = bench.run(opts)
    assert len(pooled) == 15 and all(r["trials"] == 2 for r in pooled)
    comparisons = json.loads((destination / "paired_comparisons.json").read_text())
    assert len(comparisons) == 22 and all(r["days"] == 2 for r in comparisons)
    for row in comparisons:
        if row["regime"] == "supervised" and row["k"] == "0":
            assert row["wer"]["ci95"] == [0., 0.] and row["wer"]["sign_flip_p"] == 1.
    pred = load_predictions_csv(destination / "ortho4x128/k1/s42/val_greedy_real.csv")
    assert pred.trial_ids == (2, 0)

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
def test_online_session_carry_with_real_greedy_tokens(tmp_path, condition, monkeypatch):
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
                                               "unsup", "0", 42, opts)
        assert [r["n_adaptation_trials"] for r in sessions] == [2, 1]
        assert torch.equal(snapshots[0][1], snapshots[1][0])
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

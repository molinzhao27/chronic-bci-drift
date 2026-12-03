"""Regression tests for cross-arm fairness, pre_adapter ordering, latent_so, and clean benchmark invariants."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT / "scripts"):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import eval_clean_geometry_bench as clean_bench
import eval_ctc_recal as ctc_eval
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw
from test_fettuccine_whisper import backbone, make_cache, save_tiny_backbone, small


def _tiny_whisper(in_channels: int = 512) -> fw.FettuccineWhisper:
    cfg = WhisperConfig(
        vocab_size=51865,
        num_mel_bins=80,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        d_model=32,
        max_source_positions=64,
        max_target_positions=32,
        pad_token_id=50257,
        eos_token_id=50257,
        bos_token_id=50258,
        decoder_start_token_id=50258,
    )
    return fw.FettuccineWhisper(WhisperForConditionalGeneration(cfg), widths=(32, 32), in_channels=in_channels)


@pytest.mark.parametrize("condition", fw.CONDITIONS)
def test_cross_arm_augmentation_parity_whisper(condition):
    mdl = _tiny_whisper(512)
    mdl.configure(condition, adapt_augment="auto")
    mdl.train()
    expected = condition not in ("zero_shot", "closed_form_shift_scale")
    assert mdl.augment.training is expected
    assert mdl.adapter.training is expected and mdl.whisper.model.encoder.training is expected
    mdl.eval()
    assert mdl.augment.training is False


@pytest.mark.parametrize("condition", ctc.CONDITIONS)
def test_cross_arm_augmentation_parity_ctc(condition):
    mdl = ctc.CTCRecal("gru_phoneme_ctc", "willett_2023_text")
    mdl.configure(condition, adapt_augment="auto")
    mdl.train()
    expected = condition not in ("zero_shot", "closed_form_shift_scale")
    assert mdl.augment.training is expected
    assert mdl.decoder.gru.dropout == (0.4 if expected else 0.)
    mdl.eval()
    assert mdl.augment.training is False


def test_pre_adapter_runs_before_augment_invariance_whisper_and_ctc():
    torch.manual_seed(0)
    trial = torch.randn(24, 512)
    g = torch.randn(512) * 0.2
    b = torch.randn(512) * 0.5

    # 1) Whisper closed_form_shift_scale vs shift_scale exact equivalence (including edge frames)
    mdl = _tiny_whisper(512)
    mdl.eval()
    mdl.configure("closed_form_shift_scale", adapt_augment="off")
    mdl.pre_adapter.delta_gain.copy_(g)
    mdl.pre_adapter.bias.copy_(b)
    out_cf = mdl.encode([trial]).last_hidden_state.detach().clone()

    mdl.configure("shift_scale", adapt_augment="off")
    with torch.no_grad():
        mdl.pre_adapter.delta_gain.copy_(g)
        mdl.pre_adapter.bias.copy_(b)
    out_ss = mdl.encode([trial]).last_hidden_state.detach().clone()
    assert torch.allclose(out_cf, out_ss, atol=1e-5, rtol=1e-5)

    # 2) Whisper time masking produces exact 0.0 entering self.adapter even with huge bias + rotation
    mdl.configure("shift_scale_ortho4x128", adapt_augment="on")
    with torch.no_grad():
        mdl.pre_adapter.bias.fill_(5.0)
        mdl.pre_adapter.skew_raw.normal_(0, 0.2)
    mdl.augment.mask_time_prob = 1.0
    mdl.augment.max_time_masks = 20
    mdl.augment.max_masked_timesteps = 24
    mdl.train()
    seen = []
    hook = mdl.adapter.register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].detach().clone()))
    try:
        mdl.encode([trial])
    finally:
        hook.remove()
    assert seen, "Adapter hook did not fire"
    frame_norms = seen[0][0, :24].abs().max(dim=-1).values
    assert (frame_norms == 0.0).any(), "Time-masked frames were corrupted by pre_adapter bias!"

    # 3) CTC closed_form_shift_scale vs shift_scale exact equivalence
    trial_t12 = torch.randn(24, 256)
    g12, b12 = torch.randn(256) * 0.2, torch.randn(256) * 0.5
    c_mdl = ctc.CTCRecal("gru_phoneme_ctc", "willett_2023_text")
    c_mdl.eval()
    c_mdl.configure("closed_form_shift_scale", adapt_augment="off")
    c_mdl.pre_adapter.delta_gain.copy_(g12)
    c_mdl.pre_adapter.bias.copy_(b12)
    c_out_cf, _ = c_mdl([trial_t12])

    c_mdl.configure("shift_scale", adapt_augment="off")
    with torch.no_grad():
        c_mdl.pre_adapter.delta_gain.copy_(g12)
        c_mdl.pre_adapter.bias.copy_(b12)
    actual = []
    with c_mdl.augment.register_forward_pre_hook(lambda _, inputs: actual.append(inputs[0].detach())):
        c_out_ss, _ = c_mdl([trial_t12])
    torch.testing.assert_close(actual[0][0], (1 + g12) * trial_t12 + b12)
    assert torch.allclose(c_out_cf, c_out_ss, atol=1e-5, rtol=1e-5)


def test_ortho_half_skew_and_true_dof():
    for ch, expected_dof in ((512, 32512), (256, 16256)):
        layer = fw.InputRecalibration("ortho4x128", 42, ch)
        assert layer.true_dof() == expected_dof
        with torch.no_grad():
            layer.skew_raw[0, 1, 0] = 0.4
            assert layer.rotations()[0, 1, 0].item() == pytest.approx(np.sin(0.2), abs=1e-6)
            layer.skew_raw.normal_(0, 0.2)
        r = layer.rotations()
        eye = torch.eye(128).expand_as(r)
        assert torch.allclose(r.mT @ r, eye, atol=1e-5)
        assert torch.allclose(torch.linalg.det(r), torch.ones(ch // 128), atol=1e-5)


def test_latent_so_identity_freezing_and_gradient():
    torch.manual_seed(1)
    mdl = _tiny_whisper(512)
    trial = torch.randn(16, 512)
    mdl.eval()
    mdl.configure("zero_shot", adapt_augment="off")
    base = mdl.encode([trial]).last_hidden_state.detach().clone()

    for cond in ("latent_so", "latent_shift_scale_so", "ortho4x128_plus_latent_so"):
        mdl.configure(cond, adapt_augment="off")
        mdl.eval()
        out = mdl.encode([trial]).last_hidden_state.detach().clone()
        assert torch.allclose(base, out, atol=1e-6)
        assert all(not p.requires_grad for p in mdl.adapter.parameters())
        assert all(not p.requires_grad for p in mdl.whisper.parameters())
        mdl.train()
        loss = mdl.loss([trial], [[100, 200, 50257]], [50258, 50259, 50359, 50363])
        loss.backward()
        assert mdl.latent_adapter.skew_raw.grad is not None
        assert torch.isfinite(mdl.latent_adapter.skew_raw.grad).all()
        assert mdl.latent_adapter.skew_raw.grad.abs().sum().item() > 0.0
        if cond == "ortho4x128_plus_latent_so":
            assert mdl.pre_adapter.skew_raw.grad.abs().sum().item() > 0.0
        mdl.zero_grad()


def test_ctc_optimizer_weight_decay_parity():
    mdl = ctc.CTCRecal("gru_phoneme_ctc", "willett_2023_text")
    mdl.configure("full_finetune")
    opt_ft = ctc_eval.ctc_optimizer_for(mdl, 3e-4)
    assert len(opt_ft.param_groups) == 1 and opt_ft.param_groups[0]["weight_decay"] == 1e-5

    mdl.configure("ortho4x128")
    opt_or = ctc_eval.ctc_optimizer_for(mdl, 1e-3)
    assert len(opt_or.param_groups) == 1 and opt_or.param_groups[0]["weight_decay"] == 0.1


def test_fit_steps_token_weighted_microbatch_invariance(monkeypatch):
    torch.manual_seed(7)
    base_mdl = _tiny_whisper(128)

    class _Tok:
        prefix_tokens = [50258, 50259, 50359, 50363]

    xs = [torch.randn(10, 128), torch.randn(12, 128), torch.randn(9, 128), torch.randn(11, 128)]
    ys = [[10, 20, 50257], [30, 40, 50, 60, 70, 50257], [80, 50257], [90, 100, 110, 50257]]

    finals, gradients = [], []
    step = torch.optim.AdamW.step

    def capture_step(opt, *args, **kwargs):
        (parameter,) = opt.param_groups[0]["params"]
        gradients.append(parameter.grad.detach().clone())
        return step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_step)
    for mbs in (1, 2, 4):
        mdl = deepcopy(base_mdl)
        mdl.configure("ortho4x128", adapt_augment="off")
        clean_bench.fit_steps(
            mdl, _Tok(), xs, ys, lr=1e-2, steps=3, batch_size=4, micro_batch_size=mbs,
            seed=42, day=34, device=torch.device("cpu"), weight_decay=0.1,
        )
        finals.append(mdl.pre_adapter.skew_raw.detach().clone())
    assert len(gradients) == 9 and gradients[-1].norm() > 1e-6
    for i in (0, 1):
        for step_id in range(3):
            torch.testing.assert_close(gradients[i * 3 + step_id], gradients[6 + step_id], rtol=0, atol=1e-6)
        torch.testing.assert_close(finals[i], finals[-1], rtol=0, atol=1e-4)


def test_polar_decompose_and_word_weighted_signflip():
    # Block-diagonal rotation should have in_array_energy == 1.0
    layer = fw.InputRecalibration("ortho4x128", 42, 256)
    with torch.no_grad():
        layer.skew_raw.normal_(0, 0.15)
    # Build full 256x256 matrix corresponding to layer(I)
    eye = torch.eye(256)
    A = layer(eye).T  # since F.linear(x, A) = x @ A.T
    pol = clean_bench.polar_decompose_affine(A - eye, 256)
    assert pol["in_array_energy_dU"] > 0.999
    assert abs(pol["det_U"] - 1.0) < 1e-4
    assert pol["norm_dP"] < 1e-4
    stretch = torch.diag(torch.linspace(0.8, 1.2, 256))
    pol = clean_bench.polar_decompose_affine(A @ stretch - eye, 256)
    torch.testing.assert_close(pol["U"], A)
    torch.testing.assert_close(pol["P"], stretch)
    torch.testing.assert_close(pol["U"] @ pol["P"], A @ stretch)

    # Word-weighted sign-flip p-value
    a = {d: {"word_edits": 1, "word_edits_capped": 1, "words": 10} for d in range(8)}
    b = {d: {"word_edits": 3, "word_edits_capped": 3, "words": 10} for d in range(8)}
    p = clean_bench.word_weighted_signflip_p(a, b, list(range(8)))
    assert abs(p - 2 / 256) < 1e-9
    # Unweighted daily rates give p=0.5 here, pooled edit counts give p=1.
    diff = [-1, -1, 5]
    a = {d: {"words": w, "word_edits": max(v, 0)} for d, (w, v) in enumerate(zip([1, 1, 100], diff))}
    b = {d: {"words": a[d]["words"], "word_edits": max(-v, 0)} for d, v in enumerate(diff)}
    assert clean_bench.word_weighted_signflip_p(a, b, list(a)) == 1.0


def test_short_trials_keep_post_jitter_signal():
    torch.manual_seed(7)
    x = torch.nn.utils.rnn.pad_sequence([torch.randn(n, 256) for n in (29, 32)],
                                        batch_first=True, padding_value=-100.).requires_grad_()
    # Force overlapping time masks on both trials.
    aug = fw.FettuccineTable11Augment(mask_time_prob=1., max_time_masks=100)
    y = aug(x)
    assert (y[0, 29:] == -100).all()
    y.sum().backward()
    assert all(g.count_nonzero() for g in x.grad)
    assert not x.grad[0, 29:].count_nonzero()


def test_loop_count_and_trial_capped_pooled_wer():
    rows = [{"ref": "cat", "hyp": "cat " * 21}, {"ref": "one two three", "hyp": "one two"}]
    m = clean_bench.eval_rows_metrics(rows)
    assert (m["n_loops"], m["words"], m["word_edits"], m["word_edits_capped"]) == (1, 4, 21, 2)
    assert m["wer"] == 21 / 4 and m["wer_capped"] == 2 / 4


def test_decode_unlabeled_filters_predictions_and_deranges_targets(tmp_path):
    cache = tmp_path / "cache.h5"
    make_cache(cache)
    save_tiny_backbone(tmp_path / "backbone")
    tokenizer = WhisperTokenizerFast.from_pretrained(tmp_path / "backbone", local_files_only=True)
    outputs = [
        fw.Decode([1, 0], -0.5, True), fw.Decode([1, 1], -0.49, True),
        fw.Decode([0, 0], -0.51, True), fw.Decode([0], 0., True),
        fw.Decode([0] * 4, 0., True), fw.Decode([1, 2, 0] * 3, 0., True),
        fw.Decode([0, 0], 0., False),
    ]

    class Decoder(torch.nn.Module):
        def __init__(self, ids):
            super().__init__()
            self.outputs = iter(outputs[i] for i in ids)

        def greedy(self, trials, prompt, max_tokens):
            return [next(self.outputs) for _ in trials]

    with h5py.File(cache) as h:
        split = fd.CacheSplit(h, "train")

        def decode(ids, shuffle):
            return clean_bench.decode_unlabeled_morning(
                Decoder(ids), tokenizer, split, ids, 2, torch.device("cpu"), 12, -0.5, shuffle, 42)

        xs, ys, diag = decode(list(range(7)), False)
        eos = tokenizer.eos_token_id
        assert ys == [[1, 0, eos], [1, 1, eos]]
        assert all(y != ref for y, ref in zip(ys, fd.tokenize([split.reference(0), split.reference(1)], tokenizer)))
        assert diag["n_loop_rejected"] == 3 and diag["n_pseudo_accepted"] == 2
        assert diag["n_unlabeled_pool"] == 7 and diag["pseudo_wer_diag"] == 1.0
        for i, x in enumerate(xs):
            torch.testing.assert_close(x, split.spikes(i))
        shuffled_xs, labels, _ = decode(list(range(7)), True)
        assert labels == ys[::-1]
        for x, shuffled_x in zip(xs, shuffled_xs, strict=True):
            torch.testing.assert_close(x, shuffled_x)
        xs, labels, diag = decode([0, 2], True)
        assert xs == labels == [] and diag["n_pseudo_accepted"] == 0


class _RotationTokenizer:
    prefix_tokens = [4, 5]
    eos_token_id = 3

    def __call__(self, texts, **kwargs):
        return SimpleNamespace(input_ids=[[0, 1] for _ in texts])


@pytest.fixture
def rotation_day(monkeypatch):
    """Record actual optimizer calls and provide repeatable pseudo-label acceptance."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = small(256)
    earlier, scoring = [10, 11, 12, 13], [21, 22]
    spikes = {i: torch.randn(17, 256) for i in earlier}
    train = SimpleNamespace(spikes=spikes.__getitem__, reference=lambda i: "ab")
    args = SimpleNamespace(suite="iter_rot", steps=6, seed=42, adapt_augment="off", batch_size=2,
                           micro_batch_size=2, max_tokens=4, semi_confidence=-0.5)
    start = fd.learned_state(model)
    arms = clean_bench.RotationArms(model, _RotationTokenizer(), train, {1: (earlier, scoring)},
                                    {1: start}, args, torch.device("cpu"))
    fits, decodes, restores = [], [], []
    # Each supplied count controls precisely one decode invocation.
    accepted = []
    frozen = {n: p.detach().clone() for n, p in model.named_parameters()
              if n.startswith(("adapter.", "whisper."))}

    def assert_frozen():
        for name, param in model.named_parameters():
            if name in frozen:
                assert not param.requires_grad and torch.equal(param, frozen[name]), name

    original_fit = clean_bench.fit_steps
    original_restore = fd.restore

    def restore(model, state):
        assert state is start
        restores.append(model.condition)
        original_restore(model, state)

    def fit(model, tokenizer, xs, ys, lr, steps, batch_size, micro_batch_size, seed, day, device, weight_decay):
        assert_frozen()
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert params and all(torch.count_nonzero(p) == 0 for p in params.values())
        ids = [next(i for i in earlier if spikes[i] is x) for x in xs]
        fits.append((model.condition, lr, steps, seed, set(params), ids, ys))
        assert weight_decay == 0.1
        updates = original_fit(model, tokenizer, xs, ys, lr, steps, batch_size, micro_batch_size,
                               seed, day, device, weight_decay)
        if updates:
            assert all(torch.count_nonzero(p) > 0 for p in params.values())
        assert_frozen()
        return updates

    def decode(model, tokenizer, split, rem_ids, micro_batch_size, device, max_tokens, confidence, shuffle, seed):
        assert_frozen()
        assert split is train and set(scoring).isdisjoint(rem_ids)
        learned = any(torch.count_nonzero(p) > 0 for p in model.parameters() if p.requires_grad)
        decodes.append((model.condition, list(rem_ids), bool(learned), shuffle, seed))
        count = accepted.pop(0)
        assert 0 <= count <= len(rem_ids)
        return ([spikes[i] for i in rem_ids[:count]], [[len(decodes), 0, 3] for _ in range(count)],
                {"n_pseudo_accepted": count, "n_unlabeled_pool": len(rem_ids),
                 "n_loop_rejected": len(rem_ids) - count, "pseudo_wer_diag": 1 / len(decodes) if count else None})

    monkeypatch.setattr(fd, "restore", restore)
    monkeypatch.setattr(clean_bench, "fit_steps", fit)
    monkeypatch.setattr(clean_bench, "decode_unlabeled_morning", decode)
    try:
        yield SimpleNamespace(arms=arms, model=model, fits=fits, decodes=decodes, restores=restores,
                              accepted=accepted, assert_frozen=assert_frozen)
        assert not accepted
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize(("teacher", "teacher_lr", "expected_rate", "seed_steps"), [
    ("start", 3e-4, None, 0), ("block", 3e-4, 3e-4, 1), ("block", 2e-4, 2e-4, 1),
])
def test_semi_rotation_separates_compact_teacher(rotation_day, teacher, teacher_lr, expected_rate, seed_steps):
    d = rotation_day
    cond = "ortho4x128_plus_latent_so"
    d.accepted.append(2)
    _, diag = d.arms.make_semi_rot_arm(cond, 1e-3, False, teacher, teacher_lr)(1, [10, 11])
    assert (diag["teacher_steps"], diag["final_steps"], diag["optimizer_steps"]) == (seed_steps, 6 - seed_steps, 6)
    if seed_steps:
        initial, final = d.fits
        assert initial == ("ortho4x128", expected_rate, seed_steps, 42, {"pre_adapter.skew_raw"},
                           [10, 11], [[0, 1, 3]] * 2)
    else:
        final, = d.fits
    assert d.decodes[0][:3] == ("ortho4x128" if seed_steps else "zero_shot", [12, 13], bool(seed_steps))
    assert final[:5] == (cond, 1e-3, 6 - seed_steps, 819, {"pre_adapter.skew_raw", "latent_adapter.skew_raw"})
    assert final[5:] == ([10, 11, 10, 11, 12, 13], [[0, 1, 3]] * 4 + [[1, 0, 3]] * 2)
    assert d.restores == [d.decodes[0][0]]


@pytest.mark.parametrize(("teacher", "labeled", "steps", "expected"), [
    ("start", False, 6, (0, 3, 3)), ("start", True, 4, (0, 2, 2)),
    ("block", False, 5, (0, 2, 3)), ("block", True, 6, (1, 2, 3)),
    ("block", True, 3, (1, 1, 1)), ("block", True, 4, (1, 1, 2)),
])
def test_iter_rot_fresh_fits_frozen_weights_and_step_parity(rotation_day, teacher, labeled, steps, expected):
    d = rotation_day
    obs = [10, 11] if labeled else []
    rem = [12, 13] if labeled else [10, 11, 12, 13]
    raw, combined = "ortho4x128", "ortho4x128_plus_latent_so"
    d.arms.args.steps = steps
    d.accepted.extend([2, 1])
    n_params, diag = d.arms.make_iter_rot_arm(combined, 1e-3, False, teacher)(1, obs)
    assert tuple(diag[k] for k in ("teacher_steps", "r1_steps", "r2_steps")) == expected
    assert sum(expected) == diag["optimizer_steps"] == steps
    assert n_params == sum(p.numel() for p in d.model.parameters() if p.requires_grad)
    seed_steps, r1_steps, r2_steps = expected
    first = raw if seed_steps else "zero_shot"
    seed_parts = (combined, raw, teacher, 1, len(obs))
    assert d.decodes == [
        (first, rem, bool(seed_steps), False, clean_bench.stable_seed(42, "iter_r1", *seed_parts)),
        (raw, rem, bool(r1_steps), False, clean_bench.stable_seed(42, "iter_r2", *seed_parts)),
    ]
    assert d.restores == [first, raw]
    if seed_steps:
        assert d.fits[0][:5] == (raw, 3e-4, seed_steps, 42, {"pre_adapter.skew_raw"})
    r1, r2 = d.fits[-2:]
    assert r1 == (raw, 1e-3, r1_steps, 597, {"pre_adapter.skew_raw"},
                  obs * 2 + rem[:2], [[0, 1, 3]] * (2 * len(obs)) + [[1, 0, 3]] * 2)
    assert r2 == (combined, 1e-3, r2_steps, 819, {"pre_adapter.skew_raw", "latent_adapter.skew_raw"},
                  obs * 2 + rem[:1], [[0, 1, 3]] * (2 * len(obs)) + [[2, 0, 3]])
    assert (diag["r1_unlabeled_used"], diag["r2_unlabeled_used"]) == (2, 1)
    assert (diag["n_unlabeled_used"], diag["n_unlabeled_total"]) == (1, len(rem))
    assert (diag["r1_pseudo_wer_diag"], diag["r2_pseudo_wer_diag"]) == (1., 0.5)
    assert (diag["r1_loop_rejected"], diag["r2_loop_rejected"]) == (len(rem) - 2, len(rem) - 1)
    assert diag["r1_unlabeled_total"] == diag["r2_unlabeled_total"] == len(rem)
    assert not diag["reverted_r1_empty"] and not diag["reverted_r2_empty"]


@pytest.mark.parametrize("teacher", ["start", "block"])
def test_iter_rot_wire_shuffled_in_every_fit(rotation_day, teacher):
    d = rotation_day
    shuffled = "ortho4x128_shuffled"
    d.accepted.extend([2, 2])
    _, diag = d.arms.make_iter_rot_arm(shuffled, 1e-3, False, teacher)(1, [10])
    assert [f[0] for f in d.fits] == [shuffled] * (2 + int(teacher == "block"))
    assert d.decodes[1][0] == shuffled
    assert diag["optimizer_steps"] == 6


@pytest.mark.parametrize("first_count", [0, 2])
def test_iter_rot_no_labels_reverts_to_daily_start(rotation_day, first_count):
    d = rotation_day
    d.accepted.extend([2, 0] if first_count else [0])
    n_p, diag = d.arms.make_iter_rot_arm("ortho4x128", 1e-3, True)(1, [])
    assert len(d.decodes) == (2 if first_count else 1)
    assert all(call[1] == [10, 11, 12, 13] and call[3] for call in d.decodes)
    assert diag["r1_unlabeled_used"] == first_count and diag["r1_unlabeled_total"] == 4
    assert diag["n_unlabeled_total"] == diag["r2_unlabeled_total"] == (4 if first_count else 0)
    assert n_p == 2 * 128**2
    assert diag["reverted_r1_empty"] is (first_count == 0)
    assert diag["reverted_r2_empty"] is (first_count != 0)
    assert diag["n_pseudo_accepted"] == 0
    assert diag["decode_passes"] == 2 and diag["decode_passes_executed"] == len(d.decodes)
    assert diag["r2_unlabeled_used"] == diag["n_unlabeled_used"] == 0
    assert diag["r1_steps"] == diag["optimizer_steps"] == (3 if first_count else 0)
    assert diag["teacher_steps"] == diag["r2_steps"] == 0
    assert len(d.fits) == int(bool(first_count))
    assert len(d.restores) == 2
    assert d.model.condition == "zero_shot"
    d.assert_frozen()


@pytest.mark.parametrize("steps,teacher,obs,minimum", [
    (1, "start", [], 2), (1, "start", [10], 2), (1, "block", [], 2),
    (1, "block", [10], 3), (2, "block", [10], 3),
])
def test_iterative_starved_budget(rotation_day, steps, teacher, obs, minimum):
    rotation_day.arms.args.steps = steps
    with pytest.raises(ValueError, match=f"at least {minimum} steps"):
        rotation_day.arms.make_iter_rot_arm("ortho4x128", 1e-3, False, teacher)(1, obs)


@pytest.mark.parametrize("teacher,suite", [("same", "full"), ("block", "iter_rot")])
def test_semi_starved_budget(rotation_day, teacher, suite):
    arms = rotation_day.arms
    arms.args.steps, arms.args.suite = 1, suite
    with pytest.raises(ValueError, match="at least 2 steps"):
        arms.make_semi_rot_arm("ortho4x128", 1e-3, False, teacher)(1, [10])


def test_invalid_teacher_conditions(rotation_day):
    for make in (rotation_day.arms.make_semi_rot_arm, rotation_day.arms.make_iter_rot_arm):
        for cond in ("ortho4x128", "same", "invalid"):
            with pytest.raises(ValueError):
                make("ortho4x128", 1e-3, False, cond)


def test_no_pseudo_pool_preserves_supervised_sampling(rotation_day):
    d = rotation_day
    obs = [10, 11]
    for method, teacher, rounds in [(d.arms.make_semi_rot_arm, "block", 1),
                                    (d.arms.make_iter_rot_arm, "block", 2),
                                    (d.arms.make_semi_rot_arm, "same", 1)]:
        d.arms.args.suite = "full" if teacher == "same" else "iter_rot"
        d.accepted.extend([0] * rounds)
        d.fits.clear()
        method("ortho4x128", 1e-3, False, teacher)(1, obs)
        assert d.fits[0][5] == obs
        assert all(f[5] == (obs * 2 if teacher == "same" else obs) for f in d.fits[1:])
        assert all(len(f[5]) == len(f[6]) for f in d.fits)


def test_contrasts_use_signed_pooled_point_deltas_and_separate_capped_test():
    # Raw differences are +2 every day. Trial-capped differences are -1, +2 and 0.
    refs = [["a", "a"], ["a b"], ["a"]]
    hyps_a = [["b b b b", "a"], ["x x"], ["x x x"]]
    hyps_b = [["b", "b"], ["a b"], ["x"]]

    def record(arm, hyps):
        rows = [[{"ref": ref, "hyp": hyp} for ref, hyp in zip(rs, hs, strict=True)]
                for rs, hs in zip(refs, hyps, strict=True)]
        pooled = clean_bench.eval_rows_metrics([r for day in rows for r in day])
        return dict(k="0", arm=arm, wer_common=pooled["wer"], wer_common_capped=pooled["wer_capped"],
                    per_day={str(d): clean_bench.eval_rows_metrics(day) for d, day in enumerate(rows)})

    a = record("iter2_ortho4x128_lr1e3", hyps_a)
    b = record("unsup_ortho4x128_lr1e3", hyps_b)
    contrast, = clean_bench.paired_rotation_contrasts([a, b], ["0"], [0, 1, 2])
    assert (contrast["arm_a"], contrast["arm_b"]) == (a["arm"], b["arm"])
    assert (contrast["delta_pp"], contrast["delta_capped_pp"]) == pytest.approx((120., 20.))
    assert (contrast["p_raw"], contrast["p_capped"]) == (.25, 1.)


def test_concurrent_cache_publication_preserves_first_complete_file(tmp_path):
    path = tmp_path / "prev.pt"
    clean_bench.save_prev_states_cache(path, {"meta": {"seed": 1}}, False)
    original = path.read_bytes()
    clean_bench.save_prev_states_cache(path, {"meta": {"seed": 2}}, False)
    assert path.read_bytes() == original


def test_single_round_final_fit_step_match(rotation_day):
    d = rotation_day
    d.accepted.append(2)
    _, diag = d.arms.make_semi_rot_arm("ortho4x128", 1e-3, False, "start", steps_override=3)(1, [])
    assert diag["optimizer_steps"] == d.fits[0][2] == 3


def test_round_diagnostics_follow_each_real_decode(tmp_path):
    path = tmp_path / "cache.h5"
    make_cache(path, "willett_2023_text", 256)
    save_tiny_backbone(tmp_path / "backbone")
    tokenizer = WhisperTokenizerFast.from_pretrained(tmp_path / "backbone", local_files_only=True)

    class ScriptedWhisper(fw.FettuccineWhisper):
        def greedy(self, trials, prompt, max_tokens):
            return [next(self.outputs) for _ in trials]

    model = ScriptedWhisper(backbone(), widths=(16, 12, 8, 4), in_channels=256)
    args = SimpleNamespace(suite="iter_rot", steps=6, seed=42, adapt_augment="off", batch_size=2,
                           micro_batch_size=2, max_tokens=8, semi_confidence=-0.5)
    # Morning references are "ab". R1 has two wrong accepted "ba" predictions and one loop.
    # R2 has one correct "ab" prediction and two loops, then an independent run rejects all of R2.
    wrong, correct, loop = (fw.Decode(tokens, 0., True) for tokens in ([1, 0], [0, 1], [1]))
    with h5py.File(path) as h:
        arms = clean_bench.RotationArms(model, tokenizer, fd.CacheSplit(h, "train"), {1: ([2, 3, 4], [])},
                                        {1: fd.learned_state(model)}, args, torch.device("cpu"))
        adapt = arms.make_iter_rot_arm("ortho4x128", 1e-3, False)
        for r2 in ([correct, loop, loop], [loop] * 3):
            model.outputs = iter([wrong, wrong, loop, *r2])
            n_p, stats = adapt(1, [])
            accepted = int(correct in r2)
            assert (stats["r1_unlabeled_used"], stats["r1_loop_rejected"], stats["r1_pseudo_wer_diag"]) == (2, 1, 1.)
            assert (stats["r2_unlabeled_used"], stats["r2_loop_rejected"]) == (accepted, 3 - accepted)
            assert stats["r2_pseudo_wer_diag"] == (0. if accepted else None)
            assert stats["n_pseudo_accepted"] == accepted and stats["n_unlabeled_total"] == 3
            assert not stats["reverted_r1_empty"] and stats["reverted_r2_empty"] == (not accepted)
            assert n_p == 2 * 128**2 and stats["r2_steps"] == 3 * accepted


@pytest.mark.parametrize("total,expected", [(6, 1), (300, 50)])
def test_block_teacher_weights_and_wire_order(tmp_path, total, expected):
    cache = tmp_path / "cache.h5"
    make_cache(cache, "willett_2023_text", 256)
    save_tiny_backbone(tmp_path / "backbone")
    tok = WhisperTokenizerFast.from_pretrained(tmp_path / "backbone", local_files_only=True)
    clean_bench.seed_everything(111)
    model = small(256)
    args = SimpleNamespace(suite="iter_rot", steps=total, seed=17, adapt_augment="on", batch_size=1,
                           micro_batch_size=1, max_tokens=2, semi_confidence=-0.5)
    # Ensure the tiny random backbone produces two lexical tokens and EOS on every morning
    # trial. The teacher's own logits still choose the two lexical targets.
    args.max_tokens, args.semi_confidence = 3, -float("inf")
    decode_steps = 0

    def finish_after_two_tokens(module, inputs, logits):
        nonlocal decode_steps
        if not model.training:
            decode_steps += 1
            logits[..., tok.eos_token_id] = 100. if decode_steps % 3 == 0 else -100.

    model.whisper.proj_out.register_forward_hook(finish_after_two_tokens)
    cond = "ortho4x128_shuffled"
    target_order = fw.InputRecalibration(cond, args.seed, 256).order
    teachers, labels, fits = [], [], []

    class ObservedRotations(clean_bench.RotationArms):
        def _fit(self, xs, ys, lr, steps, seed, day):
            assert self.model.condition == cond
            assert torch.equal(self.model.pre_adapter.order, target_order)
            fits.append((steps, lr))
            return super()._fit(xs, ys, lr, steps, seed, day)

        def _decode(self, rem, shuf, seed):
            if len(fits) == 1:
                teachers.append(self.model.pre_adapter.skew_raw.detach().clone())
            result = super()._decode(rem, shuf, seed)
            if len(fits) == 1:
                labels.append(deepcopy(result[1:]))
            return result

    with h5py.File(cache) as h:
        train = fd.CacheSplit(h, "train")
        state = fd.learned_state(model)
        arms = ObservedRotations(model, tok, train, {1: ([2, 3, 4], [])}, {1: state}, args, torch.device("cpu"))
        for method, final_budgets in [(arms.make_semi_rot_arm, [total - expected]),
                                      (arms.make_iter_rot_arm, [(total - expected) // 2,
                                                                total - expected - (total - expected) // 2])]:
            clean_bench.seed_everything(77)
            fd.restore(model, state)
            fits.clear()
            _, diag = method(cond, 1e-3, False, "block")(1, [2])
            assert diag["teacher_steps"] == expected
            assert fits == [(expected, 3e-4)] + [(n, 1e-3) for n in final_budgets]
    assert teachers[0].count_nonzero() and torch.equal(teachers[0], teachers[1])
    assert labels[0] == labels[1] and len(labels[0][0]) == 2


@pytest.mark.parametrize("regime", ["cold_start", "warm_start"])
def test_iter_rot_cli_from_disk(tmp_path, regime):
    path, checkpoint, out = tmp_path / "cache.h5", tmp_path / "BEST.pt", tmp_path / regime
    make_cache(path)
    with h5py.File(path, "r+") as h:
        # Both future days qualify at k=10. Distinct transcripts distinguish next-day and pooled WER.
        g = h["train"]
        for key in list(g):
            del g[key]
        days = [0] + [1] * 10 + [2] * 11
        g["day_idx"], g["block"] = days, np.zeros(len(days), dtype=int)
        g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
        g["sentence"] = ["ab"] * len(days)
        g["offsets"] = np.arange(len(days) + 1) * 17
        g["spikes"] = np.random.default_rng(3).normal(size=(17 * len(days), 512)).astype("f4")
        h["val/sentence"][:] = ["a b", "ab", "a"]
        manifest = fd.manifest(fd.CacheSplit(h, "train"), fd.CacheSplit(h, "val"), pretrain_max_day=0)
    save_tiny_backbone(tmp_path / "backbone")
    model, _ = fd.load_model(tmp_path)
    # Force one lexical 'a' on each validation trial. No morning decode can finish in one token.
    model.whisper.generation_config.suppress_tokens = [1, 2]
    model.whisper.generation_config.save_pretrained(tmp_path / "backbone")
    fd.save_checkpoint(checkpoint, dict(epoch=0, manifest=manifest, model=fd.learned_state(model)))
    del model

    def run(*options):
        return subprocess.run([
            sys.executable, str(ROOT / "scripts/eval_clean_geometry_bench.py"),
            "--suite", "iter_rot", "--steps", "6", "--val-only", "--cache", str(path),
            "--checkpoint", str(checkpoint), "--out", str(out), "--regime", regime, "--device", "cpu",
            "--common-min-trials", "10", "--batch-size", "2", "--micro-batch-size", "2",
            "--prev-epochs", "1", "--max-tokens", "1", *options,
        ], env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
            capture_output=True, text=True, timeout=240)

    prev = tmp_path / "prev.pt"
    if regime == "warm_start":
        torch.save({"meta": {"seed": 999}}, prev)
        original = prev.read_bytes()
        proc = run("--budgets", "0", "3", "--prev-states-cache", str(prev))
        assert "prev_states cache metadata mismatch" in proc.stdout and prev.read_bytes() == original
        budgets = ["0", "3"]
    else:
        proc = run()
        budgets = ["0", "5", "10"]
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN_GEOMETRY_BENCH_DONE" in proc.stdout
    meta = json.loads((out / "run.json").read_text())
    assert (meta["suite"], meta["split"], meta["regime"], meta["common_days"]) == ("iter_rot", "val", regime, [1, 2])
    assert meta["budgets"] == budgets
    records = json.loads((out / "results.json").read_text())
    k0 = ["unsup_ortho4x128", "unsup_ortho4x128_150step",
          "unsup_ortho4x128_plus_latent_so", "unsup_ortho4x128_plus_latent_so_150step",
          "iter2_ortho4x128", "iter2_ortho4x128_shuffled", "iter2_ortho4x128_plus_latent_so",
          "iter2_ortho4x128_shuf_lbl"]
    labeled = ["semi_start_ortho4x128_plus_latent_so",
               "semi_block_ortho4x128", "semi_block_ortho4x128_125step",
               "semi_block_ortho4x128_plus_latent_so", "semi_block_ortho4x128_plus_latent_so_125step",
               "iter2_block_ortho4x128", "iter2_block_ortho4x128_shuffled",
               "iter2_block_ortho4x128_plus_latent_so", "iter2_block_ortho4x128_shuf_lbl"]
    expected = [("0", "baseline_k0")] + [("0", name + "_lr1e3") for name in k0]
    for k in budgets[1:]:
        expected.extend([(k, "sup_ortho4x128_lr3e4"), (k, "sup_ortho4x128_lr1e3")])
        expected.extend((k, name + "_lr1e3") for name in labeled)
    assert [(r["k"], r["arm"]) for r in records] == expected
    with (out / "results.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    for r, row in zip(records, csv_rows, strict=True):
        first, last = r["per_day"]["1"], r["per_day"]["2"]
        assert r["next_day"] == 1 and r["wer_next_day"] == first["wer"] != last["wer"]
        assert float(row["wer_next_day"]) == r["wer_next_day"]
        assert float(row["mean_adapt_sec"]) == r["mean_adapt_sec"] == (first["adapt_sec"] + last["adapt_sec"]) / 2
        arm = r["arm"]
        passes = 2 if arm.startswith("iter2_") else int(arm.startswith(("unsup_", "semi_")))
        assert r["decode_passes"] == int(row["decode_passes"]) == passes
        expected_reverts = 2 if (passes == 2 and r["k"] == "0") else 0
        assert r["n_reverted_days"] == int(row["n_reverted_days"]) == expected_reverts
        assert (r["trainable_params"] > 0) == (arm != "baseline_k0")
        for day, stats in r["per_day"].items():
            assert stats["adapt_sec"] > 0 and stats["decode_passes"] == passes
            steps = stats["optimizer_steps"]
            expected_steps = 0 if r["k"] == "0" else (4 if "_125step_" in arm else 6)
            assert steps == r["steps"] == expected_steps
            if passes == 2:
                assert stats["teacher_steps"] + stats["r1_steps"] + stats["r2_steps"] == steps
                assert stats["teacher_steps"] == int("block" in arm)
                assert stats["r1_unlabeled_used"] == stats["r2_unlabeled_used"] == stats["n_pseudo_accepted"] == 0
                assert stats["r1_unlabeled_total"] == (10 if day == "1" else 11) - int(r["k"])
                assert stats["reverted_r1_empty"] == (r["k"] == "0")
                assert not stats["reverted_r2_empty"]
            elif passes == 1:
                assert stats["teacher_steps"] + stats["final_steps"] == steps
                assert stats["teacher_steps"] == int("block" in arm)
                if "_125step_" in arm:
                    assert stats["final_steps"] == 3

    contrasts = json.loads((out / "paired_contrasts.json").read_text())
    assert len(contrasts) == 6 + 9 * (len(budgets) - 1)
    assert len({(c["k"], c["arm_a"], c["arm_b"]) for c in contrasts}) == len(contrasts)
    for c in contrasts:
        assert (c["k"], c["arm_a"]) in expected and (c["k"], c["arm_b"]) in expected
        assert c["p_raw"] == c["p_capped"] == 1 and c["delta_pp"] == c["delta_capped_pp"] == 0

    if regime == "warm_start":
        replaced = run("--budgets", "0", "--prev-states-cache", str(prev), "--overwrite-prev-states-cache")
        assert replaced.returncode == 0, replaced.stderr
        assert "saved prev_states cache" in replaced.stdout
        saved = torch.load(prev, weights_only=True)
        assert saved["meta"]["seed"] == 42 and set(saved["start_states"]) == {1, 2}
    else:
        rejected = run("--run-polar")
        assert rejected.returncode and "--run-polar is only supported with --suite full" in rejected.stderr

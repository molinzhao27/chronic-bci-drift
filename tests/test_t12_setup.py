"""Tests for T12 (willett_2023_text) dataset support, HDF5 cache, gradient checkpointing, and Colab resume."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))

from bit_experiments import stage1, t12_data  # noqa: E402
from bit_experiments.training_runtime import train_stage2_deferred  # noqa: E402

bit_env = pytest.mark.skipif(importlib.util.find_spec("peft") is None, reason="needs BIT's environment (peft)")


def _toy_records(seed: int = 0) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    out = {}
    for s_idx, split in enumerate(("train", "val", "test")):
        rows = []
        for i in range(4):
            rows.append({
                "spikes": rng.standard_normal((120 + 7 * i, 256)).astype(np.float32),
                "sentence": f"t12 {split} sentence {i}",
                "block": i + 1,
                "day": ("2022", "04", f"{10 + s_idx:02d}"),
                "block_idx": np.asarray(i),
                "day_idx": np.asarray(s_idx),
            })
        out[split] = rows
    return out


# ---------------------------------------------------------------- T12 HDF5 cache

def test_t12_cache_round_trip_is_bit_exact(tmp_path):
    ds = _toy_records(seed=11)
    cache = tmp_path / "t12.h5"
    info = t12_data.save_cache(ds, cache, compression="lzf")
    assert info["dataset"] == "willett_2023_text"
    assert info["splits"]["train"]["n_trials"] == 4
    assert info["splits"]["train"]["n_channels"] == 256

    loaded = t12_data.load_cache(cache)
    t12_data.assert_datasets_equal(ds, loaded)
    assert "holdout" not in loaded


def test_t12_cache_detects_corrupted_spikes(tmp_path):
    ds = _toy_records(seed=12)
    cache = tmp_path / "t12.h5"
    t12_data.save_cache(ds, cache, compression="lzf")
    loaded = t12_data.load_cache(cache)
    loaded["test"][0]["spikes"][0, 0] += 1e-4
    with pytest.raises(AssertionError, match="spikes differ"):
        t12_data.assert_datasets_equal(ds, loaded)


# ---------------------------------------------------------------- stage1.bit_sentence_config

@bit_env
def test_bit_sentence_config_supports_willett_and_is_idempotent():
    c1 = stage1.bit_sentence_config("willett_2023_text")
    c2 = stage1.bit_sentence_config("willett_2023_text")
    c_t15 = stage1.bit_sentence_config()

    assert c1["method"]["dataset_kwargs"]["dataset_name"] == "willett_2023_text"
    assert c1["data"]["dataset"]["area_start"] == 0 and c1["data"]["dataset"]["area_end"] == 128
    assert c1["data"]["dataset"]["features"] == ["tx1", "spikePow"]
    assert c1["data"]["dataset"]["zscore_block"] is True and c1["data"]["dataset"]["zscore_day"] is True
    assert c1["model"]["encoder"]["encoder"]["embedder"]["max_channels"] == 256
    assert c2["model"]["encoder"]["encoder"]["embedder"]["max_channels"] == 256  # no in-place *= 2 drift
    assert c1["model"]["encoder"]["encoder"]["embedder"]["max_F"] == 1250
    assert c_t15["method"]["dataset_kwargs"]["dataset_name"] == "brandman_2024_text"
    assert c_t15["model"]["encoder"]["encoder"]["embedder"]["max_channels"] == 512


# ---------------------------------------------------------------- gradient checkpointing parity

def _tiny_fast_dllm_with_lora():
    from peft import LoraConfig, get_peft_model
    from bit_experiments.fast_dllm_v2.configuration import Fast_dLLM_QwenConfig
    from bit_experiments.fast_dllm_v2.modeling import Fast_dLLM_QwenForCausalLM

    torch.manual_seed(0)
    cfg = Fast_dLLM_QwenConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=250, eos_token_id=251, bd_size=32, tie_word_embeddings=True,
    )
    model = Fast_dLLM_QwenForCausalLM(cfg)
    lora = LoraConfig(
        r=4, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, lora)
    for n, p in peft_model.named_parameters():
        if "lora_B" in n:
            nn.init.normal_(p, std=0.02)
    return peft_model


@bit_env
@pytest.mark.parametrize("mode", ["plain", "fast_step", "sync_free"])
def test_fast_dllm_gradient_checkpointing_matches_exact_grads(mode):
    from bit_experiments.diffusion_llm import block_diffusion_ce
    from bit_experiments.fast_block_diffusion import fast_block_diffusion_ce
    from bit_experiments.performance import enable_gradient_checkpointing
    from bit_experiments.sync_free_step import sync_free_ce

    ref_model = _tiny_fast_dllm_with_lora()
    ck_model = copy.deepcopy(ref_model)
    rep = enable_gradient_checkpointing(ck_model)
    assert rep == {"enabled": True, "kind": "fast_dllm", "decoders": 1, "use_reentrant": False}

    def run_step(m):
        torch.manual_seed(123)
        base = m.get_base_model()
        embed = base.get_input_embeddings()
        clean = torch.randn(2, 64, 64, requires_grad=True)
        labels = torch.full((2, 64), -100, dtype=torch.long)
        labels[0, 20:32] = torch.arange(10, 22)
        labels[1, 35:48] = torch.arange(30, 43)
        if mode == "plain":
            ce, n, logits, _ = block_diffusion_ce(base.model, base.lm_head, embed, clean, labels, 32, mask_id=252)
        elif mode == "fast_step":
            ce, n, logits, _ = fast_block_diffusion_ce(
                base.model, base.lm_head, embed, clean, labels, 32, mask_id=252, quantum=128, attention="dense",
            )
        else:
            ce, n, logits, _ = sync_free_ce(
                base.model, base.lm_head, embed, clean, labels, labels.cpu(), 32, mask_id=252,
                quantum=128, attention="dense",
            )
        ce.backward()
        lora_grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.requires_grad}
        return ce.detach(), logits.detach(), clean.grad.clone(), lora_grads

    ce_r, log_r, xgrad_r, lgrad_r = run_step(ref_model)
    ce_c, log_c, xgrad_c, lgrad_c = run_step(ck_model)

    assert torch.allclose(ce_r, ce_c, rtol=1e-6, atol=1e-6)
    assert torch.allclose(log_r, log_c, rtol=1e-5, atol=1e-5)
    assert torch.allclose(xgrad_r, xgrad_c, rtol=1e-5, atol=1e-5)
    assert lgrad_r.keys() == lgrad_c.keys() and len(lgrad_r) > 0
    for k in lgrad_r:
        assert torch.allclose(lgrad_r[k], lgrad_c[k], rtol=1e-5, atol=1e-5), f"grad mismatch on {k}"


@bit_env
def test_hf_causal_lm_gradient_checkpointing_matches_exact_grads():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from bit_experiments.performance import enable_gradient_checkpointing

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    base = Qwen2ForCausalLM(cfg)
    lora = LoraConfig(r=4, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "o_proj"])
    ref_model = get_peft_model(base, lora)
    for n, p in ref_model.named_parameters():
        if "lora_B" in n:
            nn.init.normal_(p, std=0.02)
    ck_model = copy.deepcopy(ref_model)
    rep = enable_gradient_checkpointing(ck_model)
    assert rep["enabled"] is True and rep["kind"] == "hf_causal_lm" and rep["use_reentrant"] is False

    def run_step(m):
        torch.manual_seed(7)
        x = torch.randn(2, 24, 64, requires_grad=True)
        labels = torch.full((2, 24), -100, dtype=torch.long)
        labels[:, 12:] = torch.randint(0, 256, (2, 12))
        out = m(inputs_embeds=x, labels=labels)
        out.loss.backward()
        return out.loss.detach(), x.grad.clone(), {k: p.grad.clone() for k, p in m.named_parameters() if p.requires_grad}

    l_r, xg_r, lg_r = run_step(ref_model)
    l_c, xg_c, lg_c = run_step(ck_model)
    assert torch.allclose(l_r, l_c, rtol=1e-6, atol=1e-6)
    assert torch.allclose(xg_r, xg_c, rtol=1e-5, atol=1e-5)
    for k in lg_r:
        assert torch.allclose(lg_r[k], lg_c[k], rtol=1e-5, atol=1e-5), f"grad mismatch on {k}"


# ---------------------------------------------------------------- save-last-every-eval & resume

def test_deferred_trainer_save_last_every_eval_and_resume(monkeypatch):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("bit_experiments.training_runtime.tqdm", lambda x: x)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(3, 2)

        def forward(self, x):
            y = self.w(x)
            return NS(loss=y.square().sum(), n_examples=torch.tensor(x.shape[0]), preds=y)

    class _Acc:
        is_main_process = True

        def backward(self, loss):
            loss.backward()

        def gather(self, v):
            return v

    saved_meta = []

    class _ToyTrainer:
        def __init__(self, start_epoch=1, num_epochs=4):
            self.config = NS(
                training=NS(num_epochs=num_epochs, eval_every=2, save_every=None),
                optimizer=NS(gradient_accumulation_steps=1, scheduler="cosine"),
                method=NS(model_kwargs=NS(method_name="endtoend")),
                log_to_wandb=False,
            )
            self.model = _ToyModel()
            self.metric_kwargs = NS(metric_name="WER")
            self.device_type, self.dtype = "cpu", torch.bfloat16
            self.start_epoch = start_epoch
            self.accelerator = _Acc()
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: 1.0)
            self.train_dataloader = [({"x": torch.ones(2, 3)}, {}) for _ in range(3)]
            self.saves = []
            self._wers = [0.6, 0.3]
            self._eval_idx = 0

        def print_v(self, *a, **k):
            pass

        def evaluate(self):
            w = self._wers[self._eval_idx]
            self._eval_idx += 1
            return 0.5, {"WER": w}, None, None

        def save_checkpoint(self, save_name, epoch):
            self.saves.append(("ckpt", save_name, epoch))

        def save_accelerator_state_to_resume(self, save_name, epoch):
            self.saves.append(("state", save_name, epoch))

    tr = _ToyTrainer(start_epoch=1, num_epochs=4)
    train_stage2_deferred(
        tr,
        save_last_every_eval=True,
        on_save_last=lambda **kw: saved_meta.append(kw),
    )
    # Eval at epoch 2 (saves BEST + LAST), eval at epoch 4 (saves BEST + LAST), end of training (saves LAST)
    assert ("ckpt", "LAST", 2) in tr.saves
    assert ("state", "LAST", 2) in tr.saves
    assert saved_meta[0] == {"epoch": 2, "best_metric": pytest.approx(0.4), "global_step": 7}
    assert saved_meta[1] == {"epoch": 4, "best_metric": pytest.approx(0.7), "global_step": 13}


# ---------------------------------------------------------------- train_stage2 CLI flags

@bit_env
def test_train_stage2_willett_and_cache_flags_and_default_off(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("tts_t12", ROOT / "tests" / "test_temporal_smoothing.py")
    tts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tts)

    ds = tts._toy_dataset()
    base = ["--name", "toy_default_s42", "--arm", "B", "--init", "none", "--seed", "42"]
    _, seen_default = tts._drive_train_stage2(monkeypatch, tmp_path, base, ds)
    for flag in ("dataset", "data_dir", "dataset_cache", "checkpoint_dir", "out_dir",
                 "gradient_checkpointing", "save_last_every_eval", "resume"):
        assert flag not in seen_default["args"]
    assert seen_default["config"]["method"]["dataset_kwargs"]["dataset_name"] == "brandman_2024_text"

    cache_file = tmp_path / "t12.h5"
    ckpt_dir = tmp_path / "drive_ckpts"
    out_dir = tmp_path / "drive_out"
    t12_argv = [
        "--name", "toy_t12_s42", "--arm", "B", "--init", "none", "--seed", "42",
        "--dataset", "willett_2023_text",
        "--dataset-cache", str(cache_file),
        "--checkpoint-dir", str(ckpt_dir),
        "--out-dir", str(out_dir),
        "--gradient-checkpointing",
        "--save-last-every-eval",
        "--resume",
    ]
    _, seen_t12 = tts._drive_train_stage2(monkeypatch, tmp_path, t12_argv, ds)
    assert seen_t12["config"]["method"]["dataset_kwargs"]["dataset_name"] == "willett_2023_text"
    assert seen_t12["config"]["data"]["dataset_cache"] == str(cache_file)
    assert seen_t12["config"]["dirs"]["checkpoint_dir"] == str(ckpt_dir)
    assert seen_t12["config"]["model"]["encoder"]["encoder"]["embedder"]["max_channels"] == 256


def test_slim_resume_state_round_trip_matches_uninterrupted_step(tmp_path):
    from bit_experiments import stage2

    class _ToyStage2(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(4, 4)
            self.llm = nn.Module()
            self.llm.frozen_base = nn.Linear(4, 4)
            for p in self.llm.frozen_base.parameters():
                p.requires_grad_(False)
            self.llm.lora_A = nn.Parameter(torch.randn(4, 2) * 0.1)
            self.llm.lora_B = nn.Parameter(torch.randn(2, 4) * 0.1)

        def forward(self, x):
            h = self.encoder(x)
            return self.llm.frozen_base(h) + (h @ self.llm.lora_A) @ self.llm.lora_B

    torch.manual_seed(0)
    m_ref = _ToyStage2()
    m_res = copy.deepcopy(m_ref)
    opt_ref = torch.optim.AdamW([p for p in m_ref.parameters() if p.requires_grad], lr=1e-2)
    opt_res = torch.optim.AdamW([p for p in m_res.parameters() if p.requires_grad], lr=1e-2)
    sch_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=10)
    sch_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=10)

    x1, x2 = torch.randn(3, 4), torch.randn(3, 4)
    for m, opt, sch in ((m_ref, opt_ref, sch_ref), (m_res, opt_res, sch_res)):
        m(x1).square().sum().backward()
        opt.step()
        sch.step()
        opt.zero_grad()

    ckpt = tmp_path / "LAST"
    rep = stage2.save_slim_resume_state(m_res, ckpt, epoch=5, optimizer=opt_res, lr_scheduler=sch_res)
    assert rep["has_optimizer"] is True
    assert (ckpt / stage2.SLIM).exists()
    assert (ckpt / stage2.SLIM_OPTIMIZER).exists()
    assert not (ckpt / "model.safetensors").exists()

    # Corrupt trainable weights & optimizer in a fresh copy, then restore from slim state.
    m_loaded = copy.deepcopy(m_ref)
    with torch.no_grad():
        m_loaded.encoder.weight.zero_()
        m_loaded.llm.lora_A.zero_()
    opt_loaded = torch.optim.AdamW([p for p in m_loaded.parameters() if p.requires_grad], lr=1e-2)
    sch_loaded = torch.optim.lr_scheduler.CosineAnnealingLR(opt_loaded, T_max=10)

    lrep = stage2.load_slim_resume_state(m_loaded, ckpt, optimizer=opt_loaded, lr_scheduler=sch_loaded)
    assert lrep["optimizer_restored"] is True
    assert lrep["missing_base_llm"] == 2  # frozen_base weight + bias stayed on the base LLM

    # Next optimization step must match the uninterrupted reference identically.
    for m, opt, sch in ((m_ref, opt_ref, sch_ref), (m_loaded, opt_loaded, sch_loaded)):
        m(x2).square().sum().backward()
        opt.step()
        sch.step()
        opt.zero_grad()

    for k, v in m_ref.state_dict().items():
        assert torch.allclose(v, m_loaded.state_dict()[k], atol=1e-7, rtol=1e-7), f"mismatch on {k}"

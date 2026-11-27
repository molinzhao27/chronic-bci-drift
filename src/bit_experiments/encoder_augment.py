"""E1: Stage 1 / Stage 2 neural input augmentation (docs/E2E_ROADMAP.md).

BIT's `BCI_AudioLLM.disable_masking()` turns off both `smooth_and_noise.noise` and `mask_active` in Stage 2,
leaving the neural encoder with zero input augmentation across 150 epochs. `NeuralAugment` wraps the encoder's
existing smoothing module (`PadMaskedSmoothing` or `SmoothAndNoise`) and applies speech-BCI augmentations ONLY
during `self.training` and ONLY on valid (non-padded) bins, preserving BIT's `-100` padding identically:

- Gaussian white noise (`white_noise_sd`)
- Per-trial constant channel offset (`constant_offset_sd`) simulating cross-day baseline drift
- SpecAugment-style contiguous time-span masking (`time_mask_spans`, `time_mask_max_bins`)
- Per-trial channel dropout (`channel_dropout`) forcing cross-array redundancy
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "encoder_upgrades.yaml"
PAD_VALUE = -100.0


def augment_entry(name: str) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())["augment"]
    if name not in cfg:
        raise KeyError(f"unknown augment preset {name!r} (have: {', '.join(cfg)})")
    return dict(cfg[name]) | {"name": name}


class NeuralAugment(nn.Module):
    """Wraps `encoder.smooth_and_noise`, applying noise/offset/time-mask/channel-dropout during training only."""

    def __init__(
        self,
        inner: nn.Module,
        *,
        white_noise_sd: float = 0.0,
        constant_offset_sd: float = 0.0,
        time_mask_spans: int = 0,
        time_mask_max_bins: int = 0,
        channel_dropout: float = 0.0,
    ):
        super().__init__()
        if white_noise_sd < 0 or constant_offset_sd < 0:
            raise ValueError("noise sds must be >= 0")
        if time_mask_spans < 0 or time_mask_max_bins < 0:
            raise ValueError("time mask params must be >= 0")
        if not 0.0 <= channel_dropout < 1.0:
            raise ValueError(f"channel_dropout {channel_dropout} must be in [0, 1)")
        self.inner = inner
        self.white_noise_sd = float(white_noise_sd)
        self.constant_offset_sd = float(constant_offset_sd)
        self.time_mask_spans = int(time_mask_spans)
        self.time_mask_max_bins = int(time_mask_max_bins)
        self.channel_dropout = float(channel_dropout)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        out = self.inner(spikes)
        if not self.training:
            return out
        pad = (spikes == PAD_VALUE).all(dim=-1, keepdim=True)  # (B, T, 1)
        valid = ~pad
        x = out.masked_fill(pad, 0.0)
        b, t, c = x.shape

        if self.white_noise_sd > 0:
            x = x + self.white_noise_sd * torch.randn_like(x)

        if self.constant_offset_sd > 0:
            offset = self.constant_offset_sd * torch.randn((b, 1, c), device=x.device, dtype=x.dtype)
            x = x + offset

        if self.channel_dropout > 0:
            keep = (torch.rand((b, 1, c), device=x.device) >= self.channel_dropout).to(x.dtype)
            x = x * keep

        if self.time_mask_spans > 0 and self.time_mask_max_bins > 0 and t > 1:
            lengths = valid.squeeze(-1).sum(dim=1)  # (B,)
            t_mask = torch.ones((b, t, 1), device=x.device, dtype=x.dtype)
            for i in range(b):
                valid_len = int(lengths[i].item())
                if valid_len <= 1:
                    continue
                max_w = min(self.time_mask_max_bins, max(1, valid_len // 4))
                for _ in range(self.time_mask_spans):
                    w = int(torch.randint(1, max_w + 1, (1,)).item())
                    start = int(torch.randint(0, max(1, valid_len - w + 1), (1,)).item())
                    t_mask[i, start:start + w, 0] = 0.0
            x = x * t_mask

        return x.masked_fill(pad, PAD_VALUE)


def _neural_encoder(model: nn.Module):
    """Accept either a Stage 2 BCI_* model or a standalone NDT / NeuralEncoder."""
    if hasattr(model, "neural_encoder"):
        return model.neural_encoder.encoder
    if hasattr(model, "encoder") and hasattr(model.encoder, "smooth_and_noise"):
        return model.encoder
    if hasattr(model, "smooth_and_noise"):
        return model
    raise TypeError(f"cannot locate NeuralEncoder on {type(model).__name__}")


def install_augment(model: nn.Module, spec: str | dict) -> dict:
    """Install `NeuralAugment` around `encoder.smooth_and_noise` in place and return its metadata dict."""
    cfg = augment_entry(spec) if isinstance(spec, str) else dict(spec)
    enc = _neural_encoder(model)
    if isinstance(enc.smooth_and_noise, NeuralAugment):
        raise RuntimeError("NeuralAugment is already installed on this encoder")
    params = {k: cfg[k] for k in ("white_noise_sd", "constant_offset_sd", "time_mask_spans",
                                   "time_mask_max_bins", "channel_dropout") if k in cfg}
    enc.smooth_and_noise = NeuralAugment(enc.smooth_and_noise, **params)
    return {"preset": cfg.get("name", "custom"), **params}

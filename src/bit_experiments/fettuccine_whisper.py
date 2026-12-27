"""Whisper with a temporal neural U-Net and encoder self-attention LoRA (FETTUCCINE D/F/H)."""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import optimizer as _optim_mod
from transformers import WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

GREEDY_CUDA_SYNC_EVERY = 4


FINETUNES = ("fettuccine_finetune", "fettuccine_seq_finetune", "prev_session_zero_shot")
SEQUENTIAL_INPUT_ARMS = ("ortho4x128_seq", "shift_scale_ortho4x128_seq")
INPUT_ARMS = ("closed_form_shift_scale", "shift_scale", "ortho4x128", "shift_scale_ortho4x128",
              "ortho4x128_shuffled", "shift_scale_ortho4x128_shuffled", "so512", "shift_scale_so512",
              "block_affine4x128", "lowrank_affine", "affine", *SEQUENTIAL_INPUT_ARMS)
LATENT_ARMS = ("latent_so", "latent_shift_scale_so", "ortho4x128_plus_latent_so")
NON_TRAINABLE_ARMS = ("zero_shot", "closed_form_shift_scale")
AUTO_AUGMENT = tuple(
    c for c in (*FINETUNES, "lora_only", *INPUT_ARMS, *LATENT_ARMS) if c not in NON_TRAINABLE_ARMS
)
CONDITIONS = (*FINETUNES, "zero_shot", "lora_only", *INPUT_ARMS, *LATENT_ARMS)
WIDTHS = (512, 256, 128, 64)


DATASET_PRESETS = {
    "t15": dict(lora_dropout=.25, weight_decay=.1, lr_min=1e-5, channel_gain_sd=.4,
                max_channel_masks=10, max_masked_channels=16, max_time_masks=10,
                jitter_steps=30, white_noise_sd=.5),
    "t12": dict(lora_dropout=.15, weight_decay=.05, lr_min=1e-7, channel_gain_sd=.501,
                max_channel_masks=11, max_masked_channels=8, max_time_masks=11,
                jitter_steps=16, white_noise_sd=.594),
}


def dataset_preset(name):
    """A fresh copy of the offline Whisper Tables 8 and 11 participant settings."""
    return DATASET_PRESETS[name].copy()


def word_augmentation_module():
    try:
        from . import word_augmentations
    except ImportError as exc:
        raise RuntimeError("Word augmentation and day alignment require "
                           "bit_experiments.word_augmentations") from exc
    return word_augmentations


def array_electrode_groups(in_channels: int) -> torch.Tensor:
    """Return physical 64-electrode Utah-array groupings in native electrode order.

    - T15 (512 ch = 256 electrodes x 2): four contiguous 64-electrode arrays (0..63, 64..127, 128..191, 192..255).
    - T12 (256 ch = 128 electrodes x 2, Willett et al. 2023 tuningTasks_readme.txt):
      6v superior = electrodes 32..95; 6v inferior = electrodes 0..31 + 96..127.
    """
    if in_channels <= 0 or in_channels % 128:
        raise ValueError("Array block conditions require a positive multiple of 128 channels")
    half = in_channels // 2
    if in_channels == 256:
        superior = torch.arange(32, 96)
        inferior = torch.cat((torch.arange(0, 32), torch.arange(96, 128)))
        return torch.stack((superior, inferior), dim=0)
    return torch.arange(half).reshape(in_channels // 128, 64)


def array_channel_groups(in_channels: int) -> torch.Tensor:
    """Pair each physical 64-electrode array's TX channels with its matching SBP channels."""
    groups = array_electrode_groups(in_channels)
    return torch.cat((groups, groups + in_channels // 2), dim=1)


def conv_pair(inputs, width, dropout):
    layers = []
    for channels in (inputs, width):
        layers.extend([nn.Conv1d(channels, width, 3, padding=1),
                       nn.GroupNorm(math.gcd(8, width), width), nn.GELU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


class NeuralAdapter(nn.Module):
    """Four max-pool levels, concatenated skips, and a length-preserving 50 Hz projection."""

    def __init__(self, d_model, widths=WIDTHS, in_channels=512):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.refine = nn.ModuleList()
        channels = in_channels
        for width in widths:
            self.down.append(conv_pair(channels, width, 0.1))
            channels = width
        self.bottleneck = conv_pair(channels, 2 * channels, 0.25)
        channels *= 2
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose1d(channels, width, 2, stride=2))
            self.refine.append(conv_pair(width * 2, width, 0.1))
            channels = width
        self.project = nn.Conv1d(channels, d_model, 1)

    def forward(self, spikes):
        length = spikes.size(1)
        stride = 2 ** len(self.down)
        h = F.pad(spikes.transpose(1, 2), (0, max(0, stride - length)))
        skips = []
        for layer in self.down:
            h = layer(h)
            skips.append(h)
            h = F.max_pool1d(h, 2)
        h = self.bottleneck(h)
        for up, refine, skip in zip(self.up, self.refine, reversed(skips), strict=True):
            h = up(h)
            h = F.pad(h, (0, skip.size(-1) - h.size(-1)))
            h = refine(torch.cat((skip, h), dim=1))
        return self.project(h[:, :, :length]).transpose(1, 2)


class LoRAProjection(nn.Module):
    def __init__(self, base, rank=8, dropout=.25):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.b(self.a(self.dropout(x)))  # alpha / rank = 1


class InputRecalibration(nn.Module):
    """Identity-initialized in native channel order (all TX, then all SBP).

    All adapters parameterize deviations from identity so weight decay pulls
    every arm symmetrically toward identity, and all run in fp32 for parity.
    The original arm names are stable: 4x128 uses one TX/SBP block per array
    and so512 operates on the full channel space for either participant.
    """

    def __init__(self, condition, shuffle_seed=42, in_channels=512):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown recalibration condition {condition}")
        if in_channels <= 0 or in_channels % 2:
            raise ValueError("in_channels must be positive and even (paired TX and SBP)")
        # Sequential arms use the same map and initialization as their daily-reset controls.
        condition = condition.removesuffix("_seq")
        self.in_channels = in_channels
        self.block_dim = 128
        if condition.startswith("shift_scale"):
            self.delta_gain = nn.Parameter(torch.zeros(in_channels))
            self.bias = nn.Parameter(torch.zeros(in_channels))
        if condition == "closed_form_shift_scale":
            self.register_buffer("delta_gain", torch.zeros(in_channels))
            self.register_buffer("bias", torch.zeros(in_channels))
        if "4x128" in condition:
            if in_channels % self.block_dim:
                raise ValueError("Array block conditions require a multiple of 128 channels")
            self.n_blocks = in_channels // self.block_dim
            matrix_shape = (self.n_blocks, self.block_dim, self.block_dim)
            half = in_channels // 2
            if condition.endswith("_shuffled"):
                electrodes = torch.randperm(half, generator=torch.Generator().manual_seed(shuffle_seed))
                groups = electrodes.reshape(self.n_blocks, 64)
            else:
                groups = array_electrode_groups(in_channels)
            order = torch.cat((groups, groups + half), dim=1).flatten()
            self.register_buffer("order", order)
            self.register_buffer("inverse", order.argsort())
        else:
            matrix_shape = (in_channels, in_channels)
        if "ortho4x128" in condition or condition.endswith("so512"):
            self.skew_raw = nn.Parameter(torch.zeros(matrix_shape))
        if condition == "block_affine4x128":
            self.block_delta = nn.Parameter(torch.zeros(matrix_shape))
            self.bias = nn.Parameter(torch.zeros(in_channels))
        if condition == "affine":
            self.delta_weight = nn.Parameter(torch.zeros(matrix_shape))
            self.bias = nn.Parameter(torch.zeros(in_channels))
        if condition == "lowrank_affine":
            # A nonzero initial right factor gives the zero left factor a gradient.
            # AdamW acts only on deviations from this identity initialization.
            self.register_buffer("v0", torch.randn(in_channels, 32) / math.sqrt(in_channels))
            self.u = nn.Parameter(torch.zeros(in_channels, 32))
            self.delta_v = nn.Parameter(torch.zeros(in_channels, 32))
            self.bias = nn.Parameter(torch.zeros(in_channels))

    @torch.no_grad()
    def match_moments(self, source, target, k, shrinkage=5.):
        """Blend source moments with historical moments before fitting a diagonal map."""
        if k < 0 or not math.isfinite(shrinkage) or shrinkage < 0:
            raise ValueError("Invalid shrinkage or trial count")
        if k == 0:
            self.delta_gain.zero_()
            self.bias.zero_()
            return
        alpha = k / (k + shrinkage)
        mean, std = source
        ref_mean, ref_std = target
        # Shrink the variance before dividing, keeping low-variance channels stable.
        var = alpha * std.square() + (1 - alpha) * ref_std.square()
        gain = torch.where(var > 1e-12, ref_std / var.clamp_min(1e-12).sqrt(), 1.)
        self.delta_gain.copy_(gain - 1)
        self.bias.copy_(ref_mean - gain * (alpha * mean + (1 - alpha) * ref_mean))

    def rotations(self, dtype: torch.dtype = torch.float32):
        a = self.skew_raw.to(dtype)
        # Use 0.5*(a - a^T) so generator entries move at 1x nominal LR (matching affine delta_weight).
        q = torch.linalg.matrix_exp(0.5 * (a - a.mT))
        # Correct fp32 scaling-and-squaring roundoff on the orthogonal manifold.
        identity = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
        for _ in range(2):
            q = q - .5 * (q @ (q.mT @ q - identity))
        return q

    def true_dof(self) -> int:
        """Exact free degrees of freedom (accounting for skew-symmetry of SO generators)."""
        dof = 0
        if hasattr(self, "delta_gain") and isinstance(self.delta_gain, nn.Parameter):
            dof += self.delta_gain.numel() + self.bias.numel()
        if hasattr(self, "skew_raw"):
            d = self.skew_raw.shape[-1]
            n_b = self.skew_raw.shape[0] if self.skew_raw.ndim == 3 else 1
            dof += n_b * (d * (d - 1) // 2)
        if hasattr(self, "block_delta"):
            dof += self.block_delta.numel() + self.bias.numel()
        if hasattr(self, "delta_weight"):
            dof += self.delta_weight.numel() + self.bias.numel()
        if hasattr(self, "u"):
            rank = min(self.u.shape)
            dof += rank * (2 * self.in_channels - rank) + self.bias.numel()
        return int(dof)

    def forward(self, x):
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(x.device.type, enabled=False):
            y = x.to(dt)
            if hasattr(self, "delta_gain"):
                y = (1 + self.delta_gain.to(dt)) * y + self.bias.to(dt)
            if hasattr(self, "order"):
                groups = y.index_select(-1, self.order).unflatten(-1, (self.n_blocks, self.block_dim))
                if hasattr(self, "block_delta"):
                    groups = groups + torch.einsum("...bi,bji->...bj", groups, self.block_delta.to(dt))
                else:
                    groups = torch.einsum("...bi,bji->...bj", groups, self.rotations(dt))
                y = groups.flatten(-2).index_select(-1, self.inverse)
                if hasattr(self, "block_delta"):
                    y = y + self.bias.to(dt)
            elif hasattr(self, "skew_raw"):
                y = F.linear(y, self.rotations(dt))
            elif hasattr(self, "delta_weight"):
                y = y + F.linear(y, self.delta_weight.to(dt), self.bias.to(dt))
            elif hasattr(self, "u"):
                y = y + F.linear(y @ (self.v0.to(dt) + self.delta_v.to(dt)), self.u.to(dt), self.bias.to(dt))
            return y


class LatentRecalibration(nn.Module):
    """Identity-initialized SO(d_model) manifold rotation placed between NeuralAdapter and Whisper encoder."""

    def __init__(self, condition: str, d_model: int):
        super().__init__()
        self.active = condition in LATENT_ARMS
        self.d_model = d_model
        if self.active:
            self.skew_raw = nn.Parameter(torch.zeros(d_model, d_model))
            if condition == "latent_shift_scale_so":
                self.delta_gain = nn.Parameter(torch.zeros(d_model))
                self.bias = nn.Parameter(torch.zeros(d_model))

    def rotation(self, dtype: torch.dtype = torch.float32):
        a = self.skew_raw.to(dtype)
        q = torch.linalg.matrix_exp(0.5 * (a - a.mT))
        identity = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
        for _ in range(2):
            q = q - .5 * (q @ (q.mT @ q - identity))
        return q

    def forward(self, z):
        if not self.active:
            return z
        dt = torch.float64 if z.dtype == torch.float64 else torch.float32
        with torch.autocast(z.device.type, enabled=False):
            y = z.to(dt)
            if hasattr(self, "delta_gain"):
                y = (1 + self.delta_gain.to(dt)) * y + self.bias.to(dt)
            return F.linear(y, self.rotation(dt))


class FettuccineTable11Augment(nn.Module):
    """FETTUCCINE Table 11 (Whisper T15) per-channel & temporal/global augmentations.

    Applies channel gain/offset, white noise before random Gaussian smoothing,
    temporal jitter, and channel/time masking in training; fixed midpoint
    smoothing (SD=1.25) in eval. Word-level TTS warp/crop/gain are omitted.
    """

    def __init__(
        self,
        channel_gain_sd: float = 0.4,
        channel_offset_sd: float = 0.2,
        mask_channel_prob: float = 0.1,
        max_masked_channels: int = 16,
        max_channel_masks: int = 10,
        jitter_steps: int = 30,
        mask_time_prob: float = 0.1,
        max_masked_timesteps: int = 30,
        max_time_masks: int = 10,
        white_noise_sd: float = 0.5,
        smooth_sd_range: tuple[float, float] = (0.5, 2.0),
        eval_smooth_sd: float = 1.25,
    ):
        super().__init__()
        self.channel_gain_sd = channel_gain_sd
        self.channel_offset_sd = channel_offset_sd
        self.mask_channel_prob = mask_channel_prob
        self.max_masked_channels = max_masked_channels
        self.max_channel_masks = max_channel_masks
        self.jitter_steps = jitter_steps
        self.mask_time_prob = mask_time_prob
        self.max_masked_timesteps = max_masked_timesteps
        self.max_time_masks = max_time_masks
        self.white_noise_sd = white_noise_sd
        self.smooth_sd_range = smooth_sd_range
        self.eval_smooth_sd = eval_smooth_sd
        self.register_buffer("grid", torch.arange(-6, 7).float(), persistent=False)

    def _smooth(self, x, pad, sd: float):
        kernel = (-self.grid.square() / (2.0 * sd * sd)).exp()
        kernel = kernel / kernel.sum()
        weight = kernel.to(dtype=x.dtype, device=x.device).expand(x.size(-1), 1, -1)
        out = F.conv1d(x.masked_fill(pad, 0).transpose(1, 2), weight, padding=6, groups=x.size(-1))
        return out.transpose(1, 2).masked_fill(pad, -100)

    def forward(self, x):
        pad = x.eq(-100).all(-1, keepdim=True)
        if not self.training:
            return self._smooth(x, pad, self.eval_smooth_sd)
        b, t, c = x.shape
        device, dtype = x.device, x.dtype
        y = x.masked_fill(pad, 0)
        if self.channel_gain_sd > 0:
            gain = 1.0 + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_gain_sd
            y = y * gain
        if self.channel_offset_sd > 0:
            offset = torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_offset_sd
            y = y + offset
        if self.white_noise_sd > 0:
            y = y + torch.randn_like(y) * self.white_noise_sd
        sd = float(torch.empty(()).uniform_(*self.smooth_sd_range).item())
        y = self._smooth(y.masked_fill(pad, -100), pad, sd).masked_fill(pad, 0)
        # Compute valid lengths once without GPU-blocking loops; build masks on CPU/vectorized.
        lengths_t = (~pad.squeeze(-1)).sum(dim=1)
        signal_frames = ~pad.squeeze(-1)
        if self.jitter_steps > 0 and t > 1:
            shifts = torch.randint(-self.jitter_steps, self.jitter_steps + 1, (b,), device=device)
            max_shift = (lengths_t - 1).clamp_min(0)
            shifts = shifts.clamp(-max_shift, max_shift)
            pos = torch.arange(t, device=device)[None, :]
            src = pos - shifts[:, None]
            in_bounds = (pos < lengths_t[:, None]) & (src >= 0) & (src < lengths_t[:, None])
            signal_frames = in_bounds
            src_clamped = src.clamp(0, t - 1).unsqueeze(-1).expand(-1, -1, c)
            y = torch.where(in_bounds.unsqueeze(-1), y.gather(1, src_clamped), torch.zeros_like(y))
        if self.mask_channel_prob > 0 and self.max_channel_masks > 0:
            m = self.max_channel_masks
            active = torch.rand((b, m), device=device) < self.mask_channel_prob
            widths = torch.randint(1, min(self.max_masked_channels, c) + 1, (b, m), device=device)
            starts = (torch.rand((b, m), device=device) * (c - widths + 1).clamp_min(1)).long()
            c_idx = torch.arange(c, device=device)[None, None, :]
            cmask = (active.unsqueeze(-1) & (c_idx >= starts.unsqueeze(-1)) & (c_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            cmask = cmask & ~cmask.all(dim=1, keepdim=True)
            y = y.masked_fill(cmask.unsqueeze(1), 0)
        if self.mask_time_prob > 0 and self.max_time_masks > 0 and t > 1:
            m = self.max_time_masks
            active = (torch.rand((b, m), device=device) < self.mask_time_prob) & (lengths_t[:, None] > 1)
            max_w = lengths_t[:, None].clamp_max(self.max_masked_timesteps).clamp_min(1)
            widths = (torch.rand((b, m), device=device) * max_w).long() + 1
            starts = (torch.rand((b, m), device=device) * (lengths_t[:, None] - widths + 1).clamp_min(1)).long()
            t_idx = torch.arange(t, device=device)[None, None, :]
            tmask = (active.unsqueeze(-1) & (t_idx >= starts.unsqueeze(-1)) & (t_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            # On short trials, reject a mask draw that erases every post-jitter
            # signal frame. Otherwise CTC can step on valid labels with zero input gradient.
            tmask = tmask & (signal_frames & ~tmask).any(dim=1, keepdim=True)
            y = y.masked_fill(tmask.unsqueeze(-1), 0)
        return y.masked_fill(pad, -100)


@dataclass
class Decode:
    tokens: list[int]
    mean_logprob: float
    complete: bool


def _effective_attn_dtype(x: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


def can_use_fast_whisper_encoder(whisper: nn.Module) -> bool:
    """True when WhisperEncoder uses standard hook-free bidirectional SDPA blocks with zero LayerDrop."""
    if getattr(whisper.config, "_attn_implementation", "sdpa") != "sdpa":
        return False
    enc = getattr(getattr(whisper, "model", None), "encoder", None)
    if enc is None or enc._forward_hooks or enc._forward_pre_hooks:
        return False
    if enc.training and float(getattr(enc, "layerdrop", 0.0)) > 0.0:
        return False
    return all(
        hasattr(layer, "self_attn")
        and hasattr(layer, "fc1")
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer.self_attn._forward_hooks
        and not layer.self_attn._forward_pre_hooks
        for layer in enc.layers
    )


def whisper_sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    """Analytic sinusoidal positional embeddings matching HF WhisperEncoder.embed_positions."""
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if channels <= 0 or channels % 2 != 0:
        raise ValueError(f"channels must be a positive even integer, got {channels}")
    half = channels // 2
    if half == 1:
        inv_timescales = torch.ones(1, dtype=torch.float32)
    else:
        log_timescale_increment = math.log(max_timescale) / (half - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(half, dtype=torch.float32))
    scaled_time = torch.arange(length, dtype=torch.float32).view(-1, 1) * inv_timescales.view(1, -1)
    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


def _forward_fast_whisper_encoder(encoder: nn.Module, neural: torch.Tensor) -> torch.Tensor:
    """Hook-free static-T bidirectional SDPA WhisperEncoder stack (is_causal=False, attn_mask=None)."""
    if getattr(encoder, "_fettuccine_single_gelu", False):
        x = F.gelu(encoder.conv2(encoder.conv1(neural.transpose(1, 2)))).transpose(1, 2)
    else:
        x = F.gelu(encoder.conv1(neural.transpose(1, 2)))
        x = F.gelu(encoder.conv2(x)).transpose(1, 2)
    pos = encoder.embed_positions.weight[: x.size(1)].to(device=x.device, dtype=x.dtype)
    x = F.dropout(x + pos, p=float(encoder.dropout), training=encoder.training)
    for layer in encoder.layers:
        residual = x
        h = layer.self_attn_layer_norm(x)
        a = layer.self_attn
        bsz, seq_len, embed_dim = h.shape
        q = (a.q_proj(h) * a.scaling).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
        k = a.k_proj(h).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
        v = a.v_proj(h).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
        dp = float(a.dropout) if a.training else 0.0
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=False, scale=1.0)
        ao = a.out_proj(ao.transpose(1, 2).reshape(bsz, seq_len, embed_dim))
        x = residual + F.dropout(ao, p=float(layer.dropout), training=layer.training)
        residual = x
        h = layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))
        h = F.dropout(h, p=float(layer.activation_dropout), training=layer.training)
        h = F.dropout(layer.fc2(h), p=float(layer.dropout), training=layer.training)
        x = residual + h
        if x.dtype == torch.float16:
            clamp_value = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)
    return encoder.layer_norm(x)


def can_use_fast_whisper_decoder(whisper: nn.Module) -> bool:
    """True when WhisperDecoder uses standard hook-free SDPA blocks with zero LayerDrop."""
    if getattr(whisper.config, "_attn_implementation", "sdpa") != "sdpa":
        return False
    if whisper._forward_hooks or whisper._forward_pre_hooks:
        return False
    w_model = getattr(whisper, "model", None)
    if w_model is None or w_model._forward_hooks or w_model._forward_pre_hooks:
        return False
    dec = getattr(w_model, "decoder", None)
    if dec is None or dec._forward_hooks or dec._forward_pre_hooks:
        return False
    if dec.training and float(getattr(dec, "layerdrop", 0.0)) > 0.0:
        return False
    return all(
        hasattr(layer, "self_attn")
        and hasattr(layer, "encoder_attn")
        and hasattr(layer, "fc1")
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer.self_attn._forward_hooks
        and not layer.self_attn._forward_pre_hooks
        and not layer.encoder_attn._forward_hooks
        and not layer.encoder_attn._forward_pre_hooks
        for layer in dec.layers
    )


def _forward_fast_whisper_decoder(
    decoder: nn.Module,
    input_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hook-free SDPA teacher-forced WhisperDecoder stack (use_cache=False)."""
    bsz, tgt_len = input_ids.shape
    src_len = encoder_hidden_states.size(1)
    inputs_embeds = decoder.embed_tokens(input_ids)
    pos = decoder.embed_positions.weight[:tgt_len].to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    x = F.dropout(inputs_embeds + pos, p=float(decoder.dropout), training=decoder.training)
    cross_mask = None
    if encoder_attention_mask is not None:
        target_dtype = _effective_attn_dtype(x)
        cross_mask = encoder_attention_mask.to(device=x.device)
        if cross_mask.dtype != target_dtype:
            cross_mask = torch.where(
                cross_mask < 0,
                torch.full_like(cross_mask, torch.finfo(target_dtype).min, dtype=target_dtype),
                torch.zeros_like(cross_mask, dtype=target_dtype),
            )
    for layer in decoder.layers:
        residual = x
        h = layer.self_attn_layer_norm(x)
        sa = layer.self_attn
        embed_dim = h.size(-1)
        q = (sa.q_proj(h) * sa.scaling).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        k = sa.k_proj(h).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        v = sa.v_proj(h).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        dp_sa = float(sa.dropout) if sa.training else 0.0
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp_sa, is_causal=True, scale=1.0)
        ao = sa.out_proj(ao.transpose(1, 2).reshape(bsz, tgt_len, embed_dim))
        x = residual + F.dropout(ao, p=float(layer.dropout), training=layer.training)

        residual = x
        h = layer.encoder_attn_layer_norm(x)
        ca = layer.encoder_attn
        q = (ca.q_proj(h) * ca.scaling).view(bsz, tgt_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        k = ca.k_proj(encoder_hidden_states).view(bsz, src_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        v = ca.v_proj(encoder_hidden_states).view(bsz, src_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        dp_ca = float(ca.dropout) if ca.training else 0.0
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask, dropout_p=dp_ca, is_causal=False, scale=1.0)
        ao = ca.out_proj(ao.transpose(1, 2).reshape(bsz, tgt_len, embed_dim))
        x = residual + F.dropout(ao, p=float(layer.dropout), training=layer.training)

        residual = x
        h = layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))
        h = F.dropout(h, p=float(layer.activation_dropout), training=layer.training)
        h = F.dropout(layer.fc2(h), p=float(layer.dropout), training=layer.training)
        x = residual + h
    return decoder.layer_norm(x)


class FettuccineWhisper(nn.Module):
    def __init__(self, backbone: WhisperForConditionalGeneration, widths=WIDTHS, *, adapt_augment="auto",
                 in_channels=512, lora_rank=8, lora_dropout=None, label_smoothing=0.,
                 aux_ctc_type="char28", aux_ctc_weight=0., day_input_mode="none", day_ids=None,
                 day_identity_dropout=0., dataset_preset="t15", augment_options=None,
                 extend_encoder_positions: int = 0, single_gelu: bool = False):
        super().__init__()
        defaults = DATASET_PRESETS[dataset_preset]
        if lora_dropout is None:
            lora_dropout = defaults["lora_dropout"]
        if not widths or min(widths) < 1 or lora_rank < 1 or not 0 <= lora_dropout <= 1:
            raise ValueError("Invalid adapter widths, LoRA rank or dropout")
        if not 0 <= label_smoothing <= 1 or not 0 <= aux_ctc_weight < math.inf:
            raise ValueError("Invalid label smoothing or auxiliary CTC weight")
        if aux_ctc_type not in ("char28", "phoneme41"):
            raise ValueError("Unknown auxiliary CTC vocabulary")
        if day_input_mode not in ("none", "ortho", "shift_scale_ortho") or not 0 <= day_identity_dropout <= 1:
            raise ValueError("Invalid day alignment mode or identity dropout")
        if day_identity_dropout and day_input_mode == "none":
            raise ValueError("Day identity dropout requires day alignment")
        if (isinstance(extend_encoder_positions, bool)
                or not isinstance(extend_encoder_positions, int)
                or extend_encoder_positions < 0):
            raise ValueError("extend_encoder_positions must be a non-negative integer")
        self.label_smoothing = label_smoothing
        self.aux_ctc_weight = aux_ctc_weight
        self.in_channels = in_channels
        self.extend_encoder_positions = extend_encoder_positions
        self.single_gelu = bool(single_gelu)
        self.whisper = backbone.requires_grad_(False)
        encoder = self.whisper.model.encoder
        if self.extend_encoder_positions > 0:
            self._extend_encoder_positions(self.extend_encoder_positions)
        if self.single_gelu:
            encoder._fettuccine_single_gelu = True
        # The authors' exported Whisper encoder replaces both mel convolutions with
        # frozen, bias-free identity pointwise convolutions, retaining both GELUs
        # (or a single GELU when single_gelu=True).
        for name in ("conv1", "conv2"):
            pointwise = nn.Conv1d(backbone.config.d_model, backbone.config.d_model, 1, bias=False)
            nn.init.dirac_(pointwise.weight)
            setattr(encoder, name, pointwise.requires_grad_(False))
        for layer in encoder.layers:
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(layer.self_attn, name, LoRAProjection(getattr(layer.self_attn, name), lora_rank, lora_dropout))
        self.adapter = NeuralAdapter(backbone.config.d_model, widths, in_channels)
        self.aux_ctc = (nn.Linear(backbone.config.d_model, 28 if aux_ctc_type == "char28" else 41)
                        if aux_ctc_weight else None)
        self.day_input = None
        if day_input_mode != "none":
            self.day_input = word_augmentation_module().DayInputAlignment(
                in_channels, day_ids=day_ids, mode=day_input_mode, identity_dropout=day_identity_dropout)
        aug = {k: v for k, v in defaults.items() if k not in ("lora_dropout", "weight_decay", "lr_min")}
        self.augment = FettuccineTable11Augment(**(aug | (augment_options or {})))
        self.adapt_augment = "auto"
        self.configure("fettuccine_finetune", adapt_augment)

    def _extend_encoder_positions(self, target_len: int) -> None:
        encoder = self.whisper.model.encoder
        old_emb = encoder.embed_positions
        orig_len, d_model = old_emb.weight.shape
        if target_len <= orig_len:
            old_emb.requires_grad_(False)
            return
        new_emb = nn.Embedding(
            target_len,
            d_model,
            device=old_emb.weight.device,
            dtype=old_emb.weight.dtype,
        )
        with torch.no_grad():
            new_emb.weight[:orig_len].copy_(old_emb.weight)
            ext = whisper_sinusoids(target_len, d_model)[orig_len:].to(
                device=old_emb.weight.device,
                dtype=old_emb.weight.dtype,
            )
            new_emb.weight[orig_len:].copy_(ext)
        new_emb.requires_grad_(False)
        encoder.embed_positions = new_emb
        self.whisper.config.max_source_positions = max(int(self.whisper.config.max_source_positions), target_len)
        encoder.config.max_source_positions = max(int(encoder.config.max_source_positions), target_len)
        if hasattr(encoder, "max_source_positions"):
            encoder.max_source_positions = max(int(encoder.max_source_positions), target_len)

    def _invalidate_learned_parameters_cache(self):
        self.__dict__.pop("_learned_parameters_cache", None)

    def _apply(self, fn, recurse=True):
        self._invalidate_learned_parameters_cache()
        return super()._apply(fn, recurse=recurse)

    def set_lora(self, enabled):
        self._invalidate_learned_parameters_cache()
        for layer in self.whisper.model.encoder.layers:
            for projection in layer.self_attn.children():
                if isinstance(projection, LoRAProjection):
                    projection.a.requires_grad_(enabled)
                    projection.b.requires_grad_(enabled)

    def configure(self, condition, adapt_augment=None, shuffle_seed=42):
        self._invalidate_learned_parameters_cache()
        if adapt_augment is None:
            adapt_augment = self.adapt_augment
        if adapt_augment not in ("auto", "on", "off"):
            raise ValueError("adapt_augment must be auto, on or off")
        if condition not in CONDITIONS:
            raise ValueError(f"Unsupported condition {condition}")
        self.adapt_augment = adapt_augment
        self.condition = condition
        dev = self.adapter.project.weight.device
        if condition == "ortho4x128_plus_latent_so":
            pre_cond = "ortho4x128"
        elif condition in LATENT_ARMS:
            pre_cond = "zero_shot"
        else:
            pre_cond = condition
        self.pre_adapter = InputRecalibration(pre_cond, shuffle_seed, self.in_channels).to(dev)
        self.latent_adapter = LatentRecalibration(condition, self.whisper.config.d_model).to(dev)
        finetune = condition in FINETUNES
        self.adapter.requires_grad_(finetune)
        if self.aux_ctc is not None:
            self.aux_ctc.requires_grad_(finetune)
        if self.day_input is not None:
            self.day_input.requires_grad_(finetune)
        self.set_lora(finetune or condition == "lora_only")
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.whisper.eval()
        augment = self.condition in AUTO_AUGMENT if self.adapt_augment == "auto" else self.adapt_augment == "on"
        # Frozen parameters still pass gradients through the same stochastic encoder.
        shared_dropout = augment and self.condition not in NON_TRAINABLE_ARMS
        self.adapter.train(mode and (shared_dropout or self.condition in FINETUNES))
        self.whisper.model.encoder.train(mode and (shared_dropout or self.condition in (*FINETUNES, "lora_only")))
        self.augment.train(mode and augment)
        return self

    def adapter_features(self, trials, day_ids=None):
        encoder = self.whisper.model.encoder
        capacity = encoder.embed_positions.num_embeddings
        # The released model zero-pads at the neural input, before GroupNorm. This
        # makes the embedding of a trial independent of other members of its batch.
        for x in trials:
            if x.ndim != 2 or x.shape[1] != self.in_channels or not len(x):
                layout = "T15 bins by 512" if self.in_channels == 512 else f"bins by {self.in_channels}"
                raise ValueError(f"Expected nonempty {layout}, got {x.shape}")
        raw = nn.utils.rnn.pad_sequence(trials, batch_first=True, padding_value=-100.)
        pad = raw.eq(-100).all(-1, keepdim=True)
        # Apply input recalibration unconditionally BEFORE Table-11 augmentation/smoothing
        # so zero-masked time/channel regions stay exact 0 and edge smoothing matches across all arms.
        raw = self.pre_adapter(raw).masked_fill(pad, -100.)
        if self.day_input is not None and day_ids is not None:
            raw = self.day_input(raw, day_ids).masked_fill(pad, -100.)
        raw = self.augment(raw).masked_fill(pad, 0).to(dtype=self.adapter.project.weight.dtype)
        adapter_fn = self.__dict__.get("_compiled_adapter_fn") or self.adapter
        if raw.size(1) <= capacity:
            padded = raw if raw.size(1) == capacity else F.pad(raw, (0, 0, 0, capacity - raw.size(1)))
            return adapter_fn(padded)
        windows = []
        for row, trial in zip(raw, trials, strict=True):
            h = row[:len(trial)].T
            if len(trial) > capacity:
                # Retain the whole sentence for teacher forcing and scoring. Only
                # overlength trials are compressed to fit the positional table.
                h = F.adaptive_avg_pool1d(h, capacity)
            windows.append(F.pad(h, (0, capacity - h.size(-1))).T)
        return adapter_fn(torch.stack(windows))

    def _encode_single_gelu_fallback(self, neural: torch.Tensor) -> BaseModelOutput:
        encoder = self.whisper.model.encoder
        x = F.gelu(encoder.conv2(encoder.conv1(neural.transpose(1, 2)))).transpose(1, 2)
        pos = encoder.embed_positions.weight[: x.size(1)].to(device=x.device, dtype=x.dtype)
        x = F.dropout(x + pos, p=float(encoder.dropout), training=encoder.training)
        has_head_mask = bool(encoder.layers) and (
            "layer_head_mask" in inspect.signature(encoder.layers[0].forward).parameters
        )
        for layer in encoder.layers:
            if has_head_mask:
                out = layer(x, attention_mask=None, layer_head_mask=None)
            else:
                out = layer(x, attention_mask=None)
            x = out[0] if isinstance(out, tuple) else out
        return BaseModelOutput(last_hidden_state=encoder.layer_norm(x))

    def encode_features(self, features):
        encoder = self.whisper.model.encoder
        neural = self.latent_adapter(features).to(dtype=encoder.conv1.weight.dtype)
        if can_use_fast_whisper_encoder(self.whisper) and neural.size(1) == encoder.embed_positions.weight.size(0):
            compiled_enc = self.__dict__.get("_compiled_fast_encoder")
            hidden = compiled_enc(neural) if compiled_enc is not None else _forward_fast_whisper_encoder(encoder, neural)
            return BaseModelOutput(last_hidden_state=hidden)
        if self.single_gelu:
            return self._encode_single_gelu_fallback(neural)
        return encoder(input_features=neural.transpose(1, 2), return_dict=True)

    def encode(self, trials, day_ids=None):
        return self.encode_features(self.adapter_features(trials, day_ids))

    def _decoder_hidden(self, encoder_outputs, decoder_input_ids):
        if can_use_fast_whisper_decoder(self.whisper):
            compiled_dec = self.__dict__.get("_compiled_fast_decoder")
            enc_hidden = encoder_outputs.last_hidden_state
            if compiled_dec is not None:
                return compiled_dec(decoder_input_ids, enc_hidden, None)
            return _forward_fast_whisper_decoder(self.whisper.model.decoder, decoder_input_ids, enc_hidden, None)
        return self.whisper.model.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            use_cache=False,
        ).last_hidden_state

    def forward(self, trials, decoder_input_ids, day_ids=None):
        """Teacher-forced logits given unpadded 50 Hz neural trials and decoder inputs."""
        context = self.encode(trials) if day_ids is None else self.encode(trials, day_ids)
        return self.whisper(encoder_outputs=context, decoder_input_ids=decoder_input_ids,
                            use_cache=False).logits

    def loss(self, trials, targets, prompt, *, day_ids=None, ctc_targets=None, ce_fraction=1., ctc_fraction=1.,
             staged_decoder=None, staged_ctc=None):
        """Targets contain lexical tokens and EOS. Teacher forcing never scores the prompt."""
        cfg = self.whisper.config
        dev = trials[0].device
        if staged_decoder is not None:
            decoder_ids, labels_t = staged_decoder.to(dev, non_blocking=True).unbind(0)
        else:
            inputs = [list(prompt) + list(y[:-1]) for y in targets]
            labels = [[-100] * (len(prompt) - 1) + list(y) for y in targets]
            length = max(map(len, inputs))
            if length > cfg.max_target_positions:
                raise ValueError("Transcription exceeds Whisper decoder context")
            pad_id = cfg.pad_token_id
            pair = torch.tensor(
                [[row + [pad_id] * (length - len(row)) for row in inputs],
                 [row + [-100] * (length - len(row)) for row in labels]],
                dtype=torch.long,
            ).to(dev)
            decoder_ids, labels_t = pair.unbind(0)
        features = self.adapter_features(trials, day_ids)
        context = self.encode_features(features)
        ce_dtype = torch.float64 if context.last_hidden_state.dtype == torch.float64 else torch.float32
        if self.whisper._forward_hooks or self.whisper._forward_pre_hooks:
            logits = self.whisper(encoder_outputs=context, decoder_input_ids=decoder_ids, use_cache=False).logits
            ce = F.cross_entropy(logits.to(ce_dtype).flatten(0, 1), labels_t.flatten(),
                                 label_smoothing=self.label_smoothing)
        else:
            dec_hidden = self._decoder_hidden(context, decoder_ids)
            valid = labels_t.ne(-100)
            valid_logits = self.whisper.proj_out(dec_hidden[valid]).to(ce_dtype)
            valid_labels = labels_t[valid]
            if self.label_smoothing == 0.:
                per_tok = F.cross_entropy(valid_logits, valid_labels, reduction="none")
                full_tok = per_tok.new_zeros(labels_t.numel())
                full_tok[valid.reshape(-1)] = per_tok
                ce = full_tok.sum() / valid.sum().clamp_min(1)
            else:
                ce = F.cross_entropy(valid_logits, valid_labels, label_smoothing=self.label_smoothing)
        if ctc_targets is None:
            ce_scaled = ce if ce_fraction == 1. else ce * ce_fraction
            self.__dict__["_last_loss_parts"] = (ce_scaled.detach(), ce.detach().new_zeros(()))
            return ce_scaled
        # GroupNorm sees the padded windows. CTC only sees real (possibly compressed) bins.
        frames = [min(len(x), features.size(1)) for x in trials]
        if staged_ctc is not None:
            flat_cpu, target_lengths = (staged_ctc if isinstance(staged_ctc, tuple)
                                        else (staged_ctc, list(map(len, ctc_targets))))
            flat = flat_cpu.to(features.device, non_blocking=True)
        else:
            flat = torch.tensor([v for y in ctc_targets for v in y], device=features.device, dtype=torch.long)
            target_lengths = list(map(len, ctc_targets))
        logp = self.aux_ctc(features).to(ce_dtype).log_softmax(-1).transpose(0, 1)
        ctc = F.ctc_loss(logp, flat, frames, target_lengths, blank=0, zero_infinity=True)
        ce_scaled = ce * ce_fraction
        ctc_scaled = ctc * ctc_fraction
        self.__dict__["_last_loss_parts"] = (ce_scaled.detach(), ctc_scaled.detach())
        return ce_scaled + self.aux_ctc_weight * ctc_scaled

    @torch.no_grad()
    def greedy(self, trials, prompt, max_tokens, day_ids=None):
        """English no-timestamps greedy decoding. Confidence averages raw lexical-token log P."""
        if not trials:
            return []
        self.eval()
        cfg = self.whisper.generation_config
        eos = self.whisper.config.eos_token_id
        context = self.encode(trials) if day_ids is None else self.encode(trials, day_ids)
        ids = torch.tensor(prompt, device=trials[0].device).expand(len(trials), -1)
        finished = torch.zeros(len(trials), dtype=torch.bool, device=ids.device)
        suppress_t = torch.tensor(cfg.suppress_tokens, dtype=torch.long, device=ids.device) if cfg.suppress_tokens else None
        begin_t = (torch.tensor(cfg.begin_suppress_tokens, dtype=torch.long, device=ids.device)
                   if cfg.begin_suppress_tokens else None)
        use_direct_dec = (
            not self.whisper._forward_hooks
            and not self.whisper._forward_pre_hooks
            and not self.whisper.model._forward_hooks
            and not self.whisper.model._forward_pre_hooks
        )
        max_steps = min(max_tokens, self.whisper.config.max_target_positions - len(prompt) + 1)
        if max_steps <= 0:
            return [Decode([], -math.inf, False) for _ in trials]
        sync_every = GREEDY_CUDA_SYNC_EVERY if ids.device.type == "cuda" else 1
        steps, scores, cache = [], [], None
        for step in range(max_steps):
            if use_direct_dec:
                dec_out = self.whisper.model.decoder(
                    input_ids=ids,
                    encoder_hidden_states=context.last_hidden_state,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                logits = self.whisper.proj_out(dec_out.last_hidden_state[:, -1:])[:, 0].float()
                next_cache = dec_out.past_key_values
            else:
                out = self.whisper(encoder_outputs=context, decoder_input_ids=ids, past_key_values=cache, use_cache=True)
                logits = out.logits[:, -1].float()
                next_cache = out.past_key_values
            lp = logits.log_softmax(-1)
            logits[:, eos + 1:] = -torch.inf  # all English Whisper control/timestamp IDs follow EOT
            if suppress_t is not None:
                logits[:, suppress_t] = -torch.inf
            if step == 0 and begin_t is not None:
                logits[:, begin_t] = -torch.inf
            ids = logits.argmax(-1, keepdim=True)
            steps.append(ids[:, 0])
            scores.append(lp.gather(1, ids)[:, 0])
            finished |= ids[:, 0].eq(eos)
            if (step + 1) % sync_every == 0 or step + 1 == max_steps:
                if finished.all():
                    break
            cache = next_cache
        results = []
        for tokens, logps in zip(torch.stack(steps, 1).tolist(), torch.stack(scores, 1).tolist(), strict=True):
            complete = eos in tokens
            n = tokens.index(eos) if complete else len(tokens)
            results.append(Decode(tokens[:n], sum(logps[:n]) / n if n else -math.inf, complete))
        return results


def _cuda_fused_adamw_supported(params: list[torch.Tensor]) -> bool:
    if not params or not all(
        p.device.type == "cuda" and p.is_floating_point() and not p.is_complex() for p in params
    ):
        return False
    get_devs = getattr(_optim_mod, "_get_fused_kernels_supported_devices", None)
    if callable(get_devs) and "cuda" not in get_devs():
        return False
    return True


class AdamWTwoStage(torch.optim.AdamW):
    """Legacy shared two-stage LR, or separate warmup/cosine curves from each group's activation."""

    def __init__(self, model, epochs, lora_start_epoch=35, *, lr_adapter=None, lr_lora=None,
                 lr_min=1e-5, warmup_epochs=0, weight_decay=.1, fused: bool | None = None):
        if lr_min < 0 or not math.isfinite(lr_min) or not 0 <= weight_decay < math.inf or warmup_epochs < 0:
            raise ValueError("Invalid minimum LR, warmup or weight decay")
        self.group_rates = lr_adapter is not None or lr_lora is not None or warmup_epochs > 0
        self.schedule_floor = lr_min
        self.adapter_peak = 1e-3 if lr_adapter is None else lr_adapter
        self.lora_peak = 8e-4 if lr_lora is None else lr_lora
        self.group_warmup = warmup_epochs
        all_params = list(model.parameters())
        if fused is None:
            use_fused = True if _cuda_fused_adamw_supported(all_params) else None
        else:
            use_fused = True if fused else None
        params = all_params
        if self.group_rates:
            if any(not (0 < rate < math.inf and lr_min <= rate) for rate in (self.adapter_peak, self.lora_peak)):
                raise ValueError("Group learning rates must be positive and at least --lr-min")
            adapter, lora = [], []
            for name, param in model.named_parameters():
                (lora if name.endswith((".a.weight", ".b.weight")) else adapter).append(param)
            params = [dict(params=adapter), dict(params=lora)]
        super().__init__(params, lr=1e-3, weight_decay=weight_decay, fused=use_fused)
        self.model = model
        self.epochs = epochs
        self.start = lora_start_epoch
        self.set_epoch(0)

    def load_state_dict(self, state_dict):
        target_fused = self.defaults.get("fused")
        adapted = dict(state_dict)
        adapted["param_groups"] = [
            {**pg, "fused": target_fused} for pg in state_dict["param_groups"]
        ]
        super().load_state_dict(adapted)
        for group in self.param_groups:
            group["fused"] = target_fused
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for k, val in list(st.items()):
                    if k != "step" and torch.is_tensor(val):
                        st[k] = val.clone()
                if "step" in st:
                    use_dev = bool(target_fused or group.get("capturable"))
                    step_dev = p.device if use_dev else torch.device("cpu")
                    if torch.is_tensor(st["step"]):
                        step_dtype = torch.float32 if target_fused else st["step"].dtype
                        st["step"] = st["step"].to(device=step_dev, dtype=step_dtype, copy=True)
                    else:
                        step_dtype = torch.float32 if target_fused else (
                            torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
                        )
                        st["step"] = torch.tensor(float(st["step"]), dtype=step_dtype, device=step_dev)

    def set_epoch(self, epoch):
        active = epoch >= self.start
        self.model.set_lora(active)
        if self.group_rates:
            for group, peak, start in zip(self.param_groups, (self.adapter_peak, self.lora_peak), (0, self.start)):
                step = epoch - start
                if step < 0:
                    rate = 0.
                elif step < self.group_warmup:
                    rate = peak * (step + 1) / self.group_warmup
                else:
                    rate = cosine_lr(step - self.group_warmup, self.epochs - start - self.group_warmup,
                                     peak, self.schedule_floor)
                group["lr"] = rate
            return self.param_groups[0]["lr"]
        if active:
            step, count, high, low = epoch - self.start, self.epochs - self.start, 8e-4, self.schedule_floor
        else:
            step, count, high, low = epoch, self.start, 1e-3, 8e-4
        rate = cosine_lr(step, count, high, low)
        for group in self.param_groups:
            group["lr"] = rate
        return rate


def cosine_lr(step, count, high, low):
    return low + (high - low) * (1 + math.cos(math.pi * step / max(count - 1, 1))) / 2

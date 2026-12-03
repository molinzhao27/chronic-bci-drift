"""Session-independent phoneme decoders for the chronological recalibration benchmark."""
from __future__ import annotations

import sys
from pathlib import Path

import editdistance
import torch
from torch import nn
from torch.nn import functional as F

from . import stage1
from .fettuccine_whisper import INPUT_ARMS, FettuccineTable11Augment, InputRecalibration
from .phoneme_frames import N_VOCAB
from .subword_ctc import PhonemeTokenizer

BIT_DIR = stage1.BIT_DIR
BACKBONES = ("bit_phoneme_ctc", "gru_phoneme_ctc")
DATASETS = {"brandman_2024_text": (512, 33), "willett_2023_text": (256, 15)}
FINETUNES = ("full_finetune", "seq_finetune", "prev_session_zero_shot")
CONDITIONS = (*FINETUNES, "zero_shot", *INPUT_ARMS)


def enable_bit_imports():
    if str(BIT_DIR) not in sys.path:
        sys.path.insert(0, str(BIT_DIR))


class PhonemeTargets:
    """Cache BIT's fixed G2P labels on demand, only for explicitly requested trials."""

    def __init__(self):
        enable_bit_imports()
        self.tokenizer = PhonemeTokenizer()
        self.by_split = {}

    def get(self, split, indices):
        labels = self.by_split.setdefault(split, {})
        missing = {i: split.reference(i) for i in indices if i not in labels}
        self.tokenizer.prepare(missing.values())
        labels.update((i, self.tokenizer.encode(text)) for i, text in missing.items())
        return [labels[i] for i in indices]

    def score(self, split, rows):
        refs = self.get(split, [r["trial_id"] for r in rows])
        return [dict(**row, ref=self.tokenizer.decode(ref)) for row, ref in zip(rows, refs, strict=True)]


class BitCTC(nn.Module):
    def __init__(self, dataset, init):
        super().__init__()
        enable_bit_imports()
        from utils.datasets import DATASET_TO_IDX

        ndt, self.init_report = stage1.build_encoder(stage1.bit_sentence_config(dataset), init)
        self.encoder = ndt.encoder
        if init and (self.init_report["skipped_shape"] or
                     any(not k.startswith("embedder.read_in.") for k in self.init_report["missing"])):
            raise ValueError("Incomplete BIT transformer core in --init")
        self.dataset_idx = DATASET_TO_IDX[dataset]
        # Retain only the participant's single shared read-in. No day ID enters the model.
        readins = self.encoder.embedder.read_in.embed_dict
        for key in list(readins):
            if key != str(self.dataset_idx):
                del readins[key]
        self.encoder.smooth_and_noise = nn.Identity()  # The common Table 11 frontend handles smoothing.
        width = self.encoder.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, N_VOCAB))

    def forward(self, x, lengths):
        t = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
        mask = t < lengths[:, None]
        dataset_ids = lengths.new_full((len(x),), self.dataset_idx)
        h, patched, *_ = self.encoder(x, mask.long(), t.masked_fill(~mask, 0), dataset_ids, force_mask=False)
        return self.head(h), patched.sum(1)


class GruCTC(nn.Module):
    def __init__(self, channels, hidden=512):
        super().__init__()
        self.gru = nn.GRU(channels * 4, hidden, num_layers=5, dropout=0.4, batch_first=True)
        self.head = nn.Linear(hidden, N_VOCAB)

    def forward(self, x, lengths):
        t = torch.arange(x.size(1), device=x.device)
        x = x.masked_fill((t >= lengths[:, None]).unsqueeze(-1), 0)
        x = F.pad(x, (0, 0, 0, -x.size(1) % 4)).reshape(len(x), -1, 4 * x.size(-1))
        h, _ = self.gru(x)
        return self.head(h), (lengths + 3) // 4


class CTCRecal(nn.Module):
    def __init__(self, backbone, dataset, init: Path | None = None, *, adapt_augment: str = "auto"):
        super().__init__()
        self.in_channels = DATASETS[dataset][0]
        if backbone == "bit_phoneme_ctc":
            self.decoder = BitCTC(dataset, init)
        elif backbone == "gru_phoneme_ctc" and init is None:
            self.decoder = GruCTC(self.in_channels)
        else:
            raise ValueError("Expected BIT with optional core or GRU from scratch")
        self.augment = FettuccineTable11Augment()
        self.adapt_augment = adapt_augment
        self.configure("full_finetune", adapt_augment=adapt_augment)

    def configure(self, condition, shuffle_seed=42, adapt_augment=None):
        if condition not in CONDITIONS:
            raise ValueError(f"Unsupported CTC arm {condition}")
        if adapt_augment is None:
            adapt_augment = self.adapt_augment
        if adapt_augment not in ("auto", "on", "off"):
            raise ValueError("adapt_augment must be auto, on or off")
        self.adapt_augment = adapt_augment
        self.condition = condition
        full = condition in FINETUNES
        self.decoder.requires_grad_(full)
        if isinstance(self.decoder, BitCTC):
            self.decoder.encoder.embedder.mask_token.requires_grad_(False)
        self.pre_adapter = InputRecalibration("zero_shot" if full else condition, shuffle_seed,
                                              self.in_channels).to(next(self.decoder.parameters()).device)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        full = self.condition in FINETUNES
        trainable_arm = self.condition not in ("zero_shot", "closed_form_shift_scale")
        augment = trainable_arm if self.adapt_augment == "auto" else self.adapt_augment == "on"
        dropout = full or (trainable_arm and augment)
        self.decoder.train(mode and dropout)
        if isinstance(self.decoder, GruCTC):
            # cuDNN needs a training forward to backpropagate to a frozen GRU's inputs.
            self.decoder.gru.train(mode)
            self.decoder.gru.dropout = 0.4 if dropout else 0.
        self.augment.train(mode and augment)
        return self

    def forward(self, trials):
        device = next(self.decoder.parameters()).device
        raw = nn.utils.rnn.pad_sequence(trials, batch_first=True, padding_value=-100.).to(device, torch.float32)
        lengths = torch.tensor([len(x) for x in trials], device=device)
        pad = (torch.arange(raw.size(1), device=device) >= lengths[:, None]).unsqueeze(-1)
        # Apply input recalibration unconditionally BEFORE Table-11 augmentation/smoothing.
        raw = self.pre_adapter(raw).masked_fill(pad, -100.)
        raw = self.augment(raw)
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, lengths = self.decoder(raw, lengths)
        return logits.float().log_softmax(-1), lengths

    @torch.no_grad()
    def greedy(self, trials):
        self.eval()
        return greedy_confidence(*self(trials))

    def trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def greedy_confidence(logp, lengths):
    """Collapse consecutive argmax tokens before removing blanks. Score all nonblank frames."""
    scores, best = logp.max(-1)
    valid = torch.arange(best.size(1), device=best.device) < lengths[:, None]
    nonblank = valid & best.ne(0)
    counts = nonblank.sum(1)
    confidence = (scores.masked_fill(~nonblank, 0).sum(1) / counts.clamp_min(1)).masked_fill(counts == 0, -torch.inf)
    starts = F.pad(best[:, 1:] != best[:, :-1], (1, 0), value=True)
    paths = best.masked_fill(~(starts & nonblank), 0).cpu().tolist()
    return [([i for i in path if i], c) for path, c in zip(paths, confidence.tolist(), strict=True)]


def train_batch(model, optimizer, trials, targets):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logp, frames = model(trials)
    # Identical adjacent labels require a separating blank. Never step Adam on an empty batch.
    valid = [i for i, (y, n) in enumerate(zip(targets, frames.tolist(), strict=True))
             if y and len(y) + sum(a == b for a, b in zip(y, y[1:])) <= n]
    if not valid:
        return 0., 0
    ys = [targets[i] for i in valid]
    lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    tokens = int(lens.sum())
    flat = torch.tensor([v for y in ys for v in y], device=logp.device)
    loss = F.ctc_loss(logp[valid].transpose(0, 1), flat, frames[valid].cpu(), lens, reduction="sum") / tokens
    loss.backward()
    nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 5., error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().item(), tokens


def hypotheses(model, split, ids, batch_size, tokenizer):
    rows = []
    for lo in range(0, len(ids), batch_size):
        batch = ids[lo:lo + batch_size]
        results = model.greedy([split.spikes(i) for i in batch])
        rows.extend(dict(day=int(split.days[i]), trial_id=i, hyp=tokenizer.decode(tokens))
                    for i, (tokens, _) in zip(batch, results, strict=True))
    return rows


def phoneme_errors(ref, hyp):
    tokens = ref.split()
    return editdistance.eval(tokens, hyp.split()), len(tokens)


def metrics(rows):
    if not rows:
        raise ValueError("No CTC scoring trials")
    edits, lengths = zip(*(phoneme_errors(r["ref"], r["hyp"]) for r in rows))
    return dict(per=sum(edits) / max(sum(lengths), 1), edits=sum(edits), phonemes=sum(lengths), trials=len(rows))


@torch.no_grad()
def polar_hypotheses(model, split, ids, batch_size, tokenizer, polar_factors):
    """Score right-polar maps under identical bias; preserve the live carry optimizer's parameters."""
    import numpy as np

    fitted = model.pre_adapter
    identity = np.eye(model.in_channels)
    maps, geometry = polar_factors(identity + fitted.delta_weight.detach().cpu().numpy())
    scores = {}
    try:
        for name, key in (("zero_shot", None), ("affine", "affine"), ("polar_u", "orthogonal"),
                          ("polar_p", "symmetric"), ("block_so", "block_so")):
            model.configure("affine" if key else "zero_shot")
            if key:
                model.pre_adapter.delta_weight.copy_(torch.from_numpy(maps[key] - identity))
                model.pre_adapter.bias.copy_(fitted.bias)
            scores[name] = hypotheses(model, split, ids, batch_size, tokenizer)
    finally:
        model.condition, model.pre_adapter = "affine", fitted
    return geometry, scores

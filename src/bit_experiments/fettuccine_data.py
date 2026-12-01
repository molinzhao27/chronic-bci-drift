"""Split-locked neural cache access, chronological manifests, and Whisper training batches."""
from __future__ import annotations

import csv
import hashlib
import json
from contextlib import nullcontext
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast

from .fettuccine_whisper import FettuccineWhisper
from .textmetrics import cer, wer

PAPER_DATES = ("2024.05.10", "2024.06.14", "2024.07.19", "2024.07.21", "2024.07.28")


def split_arguments(parser):
    lock = parser.add_mutually_exclusive_group()
    lock.add_argument("--val-only", dest="allow_test", action="store_false")
    lock.add_argument("--allow-test", action="store_true")
    parser.set_defaults(allow_test=False)
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="Select a scoring split. Checkpoint selection always uses historical val.")


class CacheSplit:
    """Metadata and spike access never load transcripts. Only reference() reads one label."""

    def __init__(self, cache, split, *, allow_test=False):
        if split not in ("train", "val", "test") or (split == "test" and not allow_test):
            raise ValueError("Test scoring requires explicit --allow-test")
        self.dataset = str(cache.attrs.get("dataset"))
        if self.dataset not in ("brandman_2024_text", "willett_2023_text"):
            raise ValueError(f"Expected a T15 or T12 text cache, got {self.dataset}")
        self.group = cache[split]
        self.in_channels = int(self.group["spikes"].shape[1])
        self.days = self.group["day_idx"][:]
        self.blocks = self.group["block"][:]
        # The v1 train cache retains native zero-padded trial-group order within blocks.
        # Prefer explicit physical IDs whenever a cache supplies them.
        self.trials = next((self.group[key][:] for key in ("trial_num", "trial") if key in self.group),
                           np.arange(len(self.days)))
        self.offsets = self.group["offsets"][:]
        self.dates = {}
        raw_dates = self.group["day"].asstr()[:]
        for day_idx, raw in set(zip(self.days.tolist(), raw_dates, strict=True)):
            day = date(*map(int, json.loads(raw))).isoformat().replace("-", ".")
            if self.dates.setdefault(day_idx, day) != day:
                raise ValueError(f"Conflicting cache dates for day {day_idx}")
        if len(self.offsets) != len(self.days) + 1 or np.any(np.diff(self.offsets) <= 0):
            raise ValueError("Invalid neural frame offsets")
        self._spikes = None

    def preload(self):
        if self._spikes is None:
            self._spikes = self.group["spikes"][:]
        return self

    def spikes(self, i):
        lo, hi = self.offsets[i:i + 2]
        src = self._spikes if self._spikes is not None else self.group["spikes"]
        return torch.from_numpy(src[lo:hi])

    def reference(self, i):
        return self.group["sentence"].asstr()[i]

    def indices(self, days):
        return np.flatnonzero(np.isin(self.days, days)).tolist()

    def signature(self):
        h = hashlib.sha256()
        for array in (self.days, self.blocks, self.offsets):
            h.update(array.astype("<i8").tobytes())
        return h.hexdigest()


def manifest(train, val, pretrain_max_day=None, heldout_dates=None):
    if (train.dataset, train.in_channels) != (val.dataset, val.in_channels):
        raise ValueError("Train/val dataset or channel count mismatch")
    dates = dict(sorted(train.dates.items()))
    if any(dates.get(i) != d for i, d in val.dates.items()):
        raise ValueError("Train/val session mapping mismatch")
    if list(dates.values()) != sorted(set(dates.values())):
        raise ValueError("Day indices must follow unique chronological dates")
    if pretrain_max_day is not None:
        if heldout_dates or pretrain_max_day not in dates:
            raise ValueError("Expected one valid chronological cutoff")
        future = [i for i in dates if i > pretrain_max_day]
    else:
        if train.dataset == "willett_2023_text" and heldout_dates is None:
            raise ValueError("T12 requires an explicit --pretrain-max-day or --heldout-dates")
        targets = tuple(heldout_dates if heldout_dates is not None else PAPER_DATES)
        if not targets or len(set(targets)) != len(targets) or set(targets) - set(dates.values()):
            raise ValueError(f"Held-out dates must be unique dates present in cache: {targets}")
        future = [i for i in dates if dates[i] in targets]
    past = [i for i in dates if future and i < min(future)]
    if not past or not future or not val.indices(past):
        raise ValueError("Need historical training and validation trials and at least one future day")
    return dict(past=past, future=future, dates={str(i): d for i, d in dates.items()},
                train_index_sha256=train.signature(), val_index_sha256=val.signature())


def calibration_pool(train, evaluation, day):
    score = evaluation.indices([day])
    if not score:
        return [], []
    first = min(evaluation.blocks[score])
    earlier = [i for i in train.indices([day]) if train.blocks[i] < first]
    return sorted(earlier, key=lambda i: (train.blocks[i], train.trials[i], i)), score


def select_budget(pool, budget, seed, day, selection_mode="prefix"):
    if selection_mode not in ("prefix", "random"):
        raise ValueError("Unknown selection mode")
    if budget == "all":
        return list(pool)
    k = int(budget)
    if k < 0:
        raise ValueError("Negative trial budget")
    if k > len(pool):
        return None  # insufficient labeled sentences; never report an underfilled budget
    if selection_mode == "prefix":
        return list(pool[:k])
    order = np.random.default_rng([seed, day]).permutation(len(pool))[:k]
    return [pool[i] for i in sorted(order)]


def verify_manifest(train, val, split):
    expected = manifest(train, val, heldout_dates=[split["dates"][str(i)] for i in split["future"]])
    if expected != split:
        raise ValueError("Cache does not match checkpoint chronological manifest")


def cohort_days(split, name):
    if name == "checkpoint":
        return split["future"]
    paper, tail = list(range(34, 39)), list(range(39, 45))
    days = {"fettuccine5": paper, "tail2025": tail, "all_future": paper + tail}[name]
    dates = split["dates"]
    if (any(d <= max(split["past"]) or str(d) not in dates for d in days)
            or any(d in days and dates[str(d)] != date for d, date in zip(paper, PAPER_DATES))
            or any(d in days and not dates[str(d)].startswith("2025.") for d in tail)):
        raise ValueError(f"{name} requires the corresponding post-pretraining T15 sessions")
    return days


def channel_moments(train, ids):
    """Population moments, weighted by the number of actual 20 ms frames."""
    total = torch.zeros(train.in_channels, dtype=torch.float64)
    squared = torch.zeros_like(total)
    frames = 0
    for i in ids:
        x = train.spikes(i).double()
        total += x.sum(0)
        squared += x.square().sum(0)
        frames += len(x)
    if not frames:
        raise ValueError("No calibration frames")
    mean = total / frames
    return mean.float(), (squared / frames - mean.square()).clamp_min(0).sqrt().float()


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def train_batch(model, optimizer, trials, targets, prompt, micro_batch, device):
    """One effective batch; weight unequal microbatches by their actual target-token counts."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = sum(map(len, targets))
    mean = 0.
    for lo in range(0, len(trials), micro_batch):
        ys = targets[lo:lo + micro_batch]
        xs = [x.to(device) for x in trials[lo:lo + micro_batch]]
        with autocast(device):
            loss = model.loss(xs, ys, prompt) * (sum(map(len, ys)) / total)
        loss.backward()
        mean += loss.detach().item()
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 5., error_if_nonfinite=True)
    optimizer.step()
    return mean


def tokenize(texts, tokenizer):
    return [tokens + [tokenizer.eos_token_id] for tokens in tokenizer(texts, add_special_tokens=False).input_ids]


def predictions(model, tokenizer, split, indices, micro_batch, device, max_tokens):
    rows = []
    for start in range(0, len(indices), micro_batch):
        batch = indices[start:start + micro_batch]
        with autocast(device):
            decoded = model.greedy([split.spikes(i).to(device) for i in batch], tokenizer.prefix_tokens, max_tokens)
        for i, result in zip(batch, decoded, strict=True):
            rows.append(dict(trial_id=i, ref=split.reference(i), hyp=tokenizer.decode(result.tokens),
                             day=int(split.days[i])))
    return rows


def metrics(rows):
    if not rows:
        raise ValueError("Empty scoring cohort")
    refs, hyps = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    return dict(trials=len(rows), wer=wer(refs, hyps), cer=cer(refs, hyps))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_checkpoint(path):
    """Read and fingerprint one inode even if the pretrainer atomically replaces BEST."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True), digest.hexdigest()


def save_checkpoint(path, data):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def learned_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if n.startswith("adapter.") or n.endswith((".a.weight", ".b.weight"))}


def restore(model, state):
    expected = {n for n, _ in model.named_parameters() if n.startswith("adapter.") or n.endswith((".a.weight", ".b.weight"))}
    if expected != set(state):
        raise ValueError("Checkpoint adapter/LoRA keys do not match the backbone")
    model.load_state_dict(state, strict=False)


def read_run_info(directory: Path):
    """Pre-channel-metadata runs used the 512-channel T15 model exclusively."""
    path = directory / "run.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    info.setdefault("dataset", "brandman_2024_text")
    info.setdefault("in_channels", 512)
    return info


def load_model(directory: Path):
    info = read_run_info(directory)
    backbone = WhisperForConditionalGeneration.from_pretrained(directory / "backbone", local_files_only=True)
    tokenizer = WhisperTokenizerFast.from_pretrained(directory / "backbone", local_files_only=True)
    model = FettuccineWhisper(backbone, in_channels=int(info["in_channels"]))
    model.dataset = info["dataset"]
    return model, tokenizer

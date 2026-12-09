"""Aligned training-time word transforms and physical-array input maps for speech BCIs."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .fettuccine_data import CacheSplit

Intervals = list[tuple[int, int]]
Trial = tuple[Tensor, str, Intervals | None]
_BIN_MS = 20
_FADE = 4


def ms_to_bins(intervals: Intervals | None) -> Intervals | None:
    """Convert verified half-open cache intervals to enclosing 20 ms neural bins."""
    if intervals is None:
        return None
    return [(int(a) // _BIN_MS, -(-int(b) // _BIN_MS)) for a, b in intervals]


def bins_to_ms(intervals: Intervals | None) -> Intervals | None:
    """Restore the causal prefix trainer's half-open millisecond convention."""
    if intervals is None:
        return None
    return [(int(a) * _BIN_MS, int(b) * _BIN_MS) for a, b in intervals]


def _valid(intervals, n_words, length):
    if intervals is None or n_words < 2 or len(intervals) != n_words:
        return False
    last = 0
    for span in intervals:
        try:
            start, end = span
        except (TypeError, ValueError):
            return False
        if not (isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer))
                and last <= start < end <= length):
            return False
        last = end
    return True


class SameDaySplicePool:
    """Index a verified train alignment map (in ms) by day, fetching donor spikes on demand."""

    def __init__(self, train: CacheSplit, trial_ids: Sequence[int],
                 alignments_ms: Mapping[int, Intervals | None]):
        if train.group.name != "/train":
            raise ValueError("Splice donors must come from the train cache group")
        self._train = train
        self._by_day = defaultdict(list)
        self._positions = {}
        self._intervals = {}
        for trial_id in trial_ids:
            i = index(trial_id)
            if not 0 <= i < len(train.days):
                raise ValueError(f"Unknown train trial {i}")
            intervals = ms_to_bins(alignments_ms.get(i))
            if intervals is None or len(intervals) < 2 or i in self._positions:
                continue
            day = int(train.days[i])
            bucket = self._by_day[day]
            self._positions[i] = (day, len(bucket))
            self._intervals[i] = intervals
            bucket.append(i)

    def _draw(self, day, trial_id, rng):
        pos = self._positions.get(trial_id)
        if pos is None or pos[0] != day:
            return None
        ids = self._by_day[day]
        if len(ids) < 2:
            return None
        j = int(rng.integers(len(ids) - 1))
        donor = ids[j + (j >= pos[1])]
        return self._train.spikes(donor), self._train.reference(donor), self._intervals[donor]


def _word_slice(text, tokens, start, stop):
    return text[tokens[start].start():tokens[stop - 1].end()]


def _crop(spikes, text, intervals, rng, minimum, margins):
    tokens = list(re.finditer(r"\S+", text))
    count = int(rng.integers(minimum, len(tokens))) if len(tokens) > minimum else minimum
    first = int(rng.integers(len(tokens) - count + 1))
    stop = first + count
    lead, tail = rng.integers(margins[0], margins[1], size=2, endpoint=True)
    lo = max(intervals[first - 1][1] if first else 0, intervals[first][0] - int(lead))
    hi = min(intervals[stop][0] if stop < len(tokens) else len(spikes), intervals[stop - 1][1] + int(tail))
    return (spikes[lo:hi], _word_slice(text, tokens, first, stop),
            [(a - lo, b - lo) for a, b in intervals[first:stop]])


def _warp(spikes, intervals, rng, scales, max_bins):
    # Alternate gaps and words, including the leading and trailing silence.
    edges = np.array([0, *(point for iv in intervals for point in iv), len(spikes)], dtype=np.int64)
    lengths = np.diff(edges)
    factors = rng.uniform(*scales, size=len(lengths))
    # Reject oversized segments before converting to integer or allocating a time grid.
    if np.any(factors > (max_bins + 0.5) / np.maximum(lengths, 1), where=lengths > 0):
        return spikes, intervals
    sizes = np.maximum(np.rint(lengths * factors).astype(np.int64), lengths > 0)
    total = int(sizes.sum())
    if total > max_bins or np.array_equal(sizes, lengths):
        return spikes, intervals
    ends = np.cumsum(sizes)
    segments = np.repeat(np.arange(len(sizes)), sizes)
    local = np.arange(total) - (ends - sizes)[segments]
    # Pixel-centre interpolation, clamped within each segment to avoid mixing adjacent words.
    starts = edges[segments]
    pos = starts + np.clip((local + 0.5) * lengths[segments] / sizes[segments] - 0.5, 0, lengths[segments] - 1)
    left = pos.astype(np.int64)
    right = np.minimum(left + 1, edges[segments + 1] - 1)
    indices = torch.as_tensor(np.stack((left, right)), device=spikes.device)
    weights = torch.as_tensor(pos - left, dtype=spikes.dtype, device=spikes.device)[:, None]
    warped = torch.lerp(spikes.index_select(0, indices[0]), spikes.index_select(0, indices[1]), weights)
    mapped = [(int(a), int(b)) for a, b in zip(ends[:-1:2], ends[1::2])]
    return warped, mapped


def _gain(spikes, intervals, rng, sd):
    log_gains = np.clip(rng.normal(0.0, sd, len(intervals)), -math.log(4), math.log(4))
    gains = np.ones(len(spikes), dtype=np.float64)
    for (lo, hi), factor in zip(intervals, np.exp(log_gains), strict=True):
        gains[lo:hi] = factor
    return spikes * torch.as_tensor(gains, device=spikes.device, dtype=spikes.dtype)[:, None]


def _span(rng, lo, hi):
    first = int(rng.integers(lo, hi))
    return first, int(rng.integers(first + 1, hi + 1))


def _context(x, start, lower, upper):
    # Repeat the nearest edge sample if a silence is shorter than the fade.
    idx = torch.arange(start, start + _FADE, device=x.device).clamp_(lower, upper)
    return x.index_select(0, idx)


def _splice(spikes, text, intervals, donor, rng, max_bins):
    other, other_text, other_iv = donor
    tokens = list(re.finditer(r"\S+", text))
    other_tokens = list(re.finditer(r"\S+", other_text))
    if (not _valid(other_iv, len(other_tokens), len(other)) or other.ndim != 2
            or spikes.shape[1] != other.shape[1] or spikes.device != other.device or spikes.dtype != other.dtype):
        return spikes, text, intervals

    n_spans = int(rng.integers(1, min(2, len(tokens) - 1) + 1))
    slots = sorted(rng.choice(np.arange(1, len(tokens)), n_spans, replace=False).tolist())
    cuts = [0, len(other_iv)]
    if n_spans == 2:
        cuts.insert(1, int(rng.integers(1, len(other_iv))))
    spans = [_span(rng, lo, hi) for lo, hi in zip(cuts, cuts[1:])]

    seams = []
    total = len(spikes)
    for slot, (first, stop) in zip(slots, spans, strict=True):
        prev, following = intervals[slot - 1][1], intervals[slot][0]
        cut = (prev + following) // 2
        lo, hi = max(prev, cut - _FADE), min(following, cut + _FADE)
        a, b = other_iv[first][0], other_iv[stop - 1][1]
        total += b - a + 2 * _FADE - (hi - lo)
        seams.append((slot, first, stop, cut, lo, hi, a, b))
    if total > max_bins:
        return spikes, text, intervals

    fade = (torch.arange(1, _FADE + 1, dtype=spikes.dtype, device=spikes.device) / (_FADE + 1))[:, None]
    pieces, phrases, mapped = [], [], []
    word = frame = offset = 0
    for slot, first, stop, cut, lo, hi, a, b in seams:
        # Overlap-add up to four silence bins on either side. For touching words,
        # edge extension supplies the fade while retaining every labelled word bin.
        left = _context(spikes, cut - _FADE, min(lo, cut - 1), cut - 1)
        right = _context(spikes, cut, cut, max(cut, hi - 1))
        donor_lo = other_iv[first - 1][1] if first else 0
        donor_hi = other_iv[stop][0] if stop < len(other_iv) else len(other)
        enter = _context(other, a - _FADE, donor_lo, a)
        leave = _context(other, b, b - 1, max(b - 1, donor_hi - 1))
        pieces.extend((spikes[frame:lo], torch.lerp(left, enter, fade), other[a:b], torch.lerp(leave, right, fade)))
        phrases.extend((_word_slice(text, tokens, word, slot), _word_slice(other_text, other_tokens, first, stop)))
        mapped.extend((s + offset, e + offset) for s, e in intervals[word:slot])
        donor_shift = lo + offset + _FADE - a
        mapped.extend((s + donor_shift, e + donor_shift) for s, e in other_iv[first:stop])
        offset += b - a + 2 * _FADE - (hi - lo)
        word, frame = slot, hi
    pieces.append(spikes[frame:])
    phrases.append(_word_slice(text, tokens, word, len(tokens)))
    mapped.extend((s + offset, e + offset) for s, e in intervals[word:])
    return torch.cat(pieces), " ".join(phrases), mapped


def parse_warp_range(raw):
    values = tuple(map(float, raw.split(",")))
    if len(values) != 2 or not 0 < values[0] <= values[1] < math.inf:
        raise ValueError("Expected --word-warp-range lo,hi with 0 < lo <= hi")
    return values


def augment_words(
    spikes: Tensor, text: str, word_intervals: Intervals | None, *, rng: np.random.Generator,
    word_warp_prob: float = 0.9, word_warp_range: tuple[float, float] = (0.80, 1.25),
    word_gain_sd: float = 0.6, word_crop_prob: float = 0.4, min_crop_words: int = 2,
    margin_bins: tuple[int, int] = (16, 48), word_splice_prob: float = 0.0, max_bins: int = 3000,
    splice_pool: SameDaySplicePool | None = None, split: str | None = None,
    day_idx: int | None = None, trial_id: int | None = None,
) -> Trial:
    """Augment one unpadded floating [T,C] training trial with half-open 20 ms word intervals.

    Opt in by calling this function during training. Set an individual probability or gain SD
    to zero to disable it. Crop, splice, warp, then gain run in that order. Oversized splice
    and warp proposals are discarded before allocating output, leaving the prior view intact.
    Splicing requires explicit train membership, recipient day and split-local trial ID.
    """
    if spikes.ndim != 2 or not spikes.is_floating_point():
        raise ValueError("spikes must be a floating [T,C] tensor")
    if not all(0 <= p <= 1 for p in (word_warp_prob, word_splice_prob, word_crop_prob)):
        raise ValueError("Augmentation probabilities must lie in [0,1]")
    if not (0 < word_warp_range[0] <= word_warp_range[1] < math.inf and 0 <= word_gain_sd < math.inf):
        raise ValueError("Expected a positive ordered warp range and finite nonnegative gain SD")
    if not (1 <= index(min_crop_words) and 0 <= index(margin_bins[0]) <= index(margin_bins[1])
            and 1 <= index(max_bins)):
        raise ValueError("Invalid crop word count, margins, or bin cap")
    intervals = word_intervals
    n_words = len(text.split())
    if not _valid(intervals, n_words, len(spikes)):
        return spikes, text, intervals
    if word_crop_prob and n_words >= min_crop_words and rng.random() < word_crop_prob:
        spikes, text, intervals = _crop(spikes, text, intervals, rng, min_crop_words, margin_bins)
    if (word_splice_prob and splice_pool is not None and split == "train" and len(intervals) >= 2
            and rng.random() < word_splice_prob):
        donor = splice_pool._draw(day_idx, trial_id, rng)
        if donor is not None:
            spikes, text, intervals = _splice(spikes, text, intervals, donor, rng, max_bins)
    if word_warp_prob and rng.random() < word_warp_prob:
        spikes, intervals = _warp(spikes, intervals, rng, word_warp_range, max_bins)
    if word_gain_sd:
        spikes = _gain(spikes, intervals, rng, word_gain_sd)
    return spikes, text, intervals


class DayInputAlignment(nn.Module):
    """A physical-array affine map per historical day. Unseen days use identity."""

    def __init__(self, in_channels: int = 512, num_days: int | None = None, *,
                 day_ids: Sequence[int] | None = None, mode: str = "none", identity_dropout: float = 0.0):
        super().__init__()
        if (day_ids is None) == (num_days is None):
            raise ValueError("Supply exactly one of num_days or day_ids")
        ids = tuple(range(index(num_days))) if day_ids is None else tuple(map(index, day_ids))
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected nonempty, unique day IDs")
        if in_channels < 1 or mode not in ("none", "ortho", "shift_scale_ortho") or not 0 <= identity_dropout <= 1:
            raise ValueError("Invalid channels, alignment mode, or identity dropout")
        self.in_channels = in_channels
        self.day_ids = ids
        self.mode = mode
        self.identity_dropout = identity_dropout
        self.maps = nn.ModuleDict()
        self.register_buffer("_anchor", torch.empty(0), persistent=False)
        if mode != "none":
            from .fettuccine_whisper import InputRecalibration

            for day in ids:
                self.maps[str(day)] = InputRecalibration(mode + "4x128", in_channels=in_channels)

    def _invalidate_frozen_cache(self) -> None:
        self.__dict__.pop("_frozen_affine_cache", None)

    def train(self, mode: bool = True):
        self._invalidate_frozen_cache()
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._invalidate_frozen_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._invalidate_frozen_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    @staticmethod
    def _affine_blocks(adapter, dtype):
        weight = adapter.rotations().to(dtype)
        if not hasattr(adapter, "delta_gain"):
            return weight, None
        gain = adapter.delta_gain.to(dtype)[adapter.order].view(adapter.n_blocks, adapter.block_dim)
        bias = adapter.bias.to(dtype)[adapter.order].view_as(gain)
        return weight * (1 + gain[:, None, :]), (weight @ bias[..., None]).squeeze(-1)

    @staticmethod
    def _batched_delta_and_bias(
        adapters: Sequence[nn.Module], dtype: torch.dtype, *, clone_params: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """Compute (I - W) and bias across K day adapters in one batched matrix_exp call."""
        first = adapters[0]
        n_blocks, block_dim = first.n_blocks, first.block_dim
        a = torch.stack(
            [(ad.skew_raw.detach().clone() if clone_params else ad.skew_raw).float() for ad in adapters], dim=0
        )
        q = torch.linalg.matrix_exp(0.5 * (a - a.mT))
        identity_f32 = torch.eye(block_dim, device=q.device, dtype=q.dtype)
        for _ in range(2):
            q = q - 0.5 * (q @ (q.mT @ q - identity_f32))
        weight = q.to(dtype)
        identity = identity_f32.to(dtype)
        if not hasattr(first, "delta_gain"):
            return identity - weight, None
        order = first.order.detach().clone() if clone_params else first.order
        gains = torch.stack(
            [
                (ad.delta_gain.detach().clone() if clone_params else ad.delta_gain).to(dtype).index_select(0, order)
                for ad in adapters
            ],
            dim=0,
        ).view(len(adapters), n_blocks, block_dim)
        biases = torch.stack(
            [
                (ad.bias.detach().clone() if clone_params else ad.bias).to(dtype).index_select(0, order)
                for ad in adapters
            ],
            dim=0,
        ).view(len(adapters), n_blocks, block_dim)
        eff_w = weight * (1 + gains[:, :, None, :])
        eff_b = (weight @ biases[..., None]).squeeze(-1)
        return identity - eff_w, eff_b

    def _get_frozen_table(self, device: torch.device, dtype: torch.dtype):
        versions = tuple(-1 if p.is_inference() else p._version for p in self.maps.parameters())
        cache = self.__dict__.get("_frozen_affine_cache")
        key = (device, dtype, versions)
        if cache is not None and cache[0] == key:
            return cache[1]
        keys = list(self.maps.keys())
        adapters = [self.maps[k] for k in keys]
        with torch.inference_mode(False), torch.no_grad():
            delta_w, eff_b = self._batched_delta_and_bias(adapters, dtype, clone_params=True)
            delta_w = delta_w.detach().clone()
            eff_b = eff_b.detach().clone() if eff_b is not None else None
        key_to_idx = {k: idx for idx, k in enumerate(keys)}
        entry = (key_to_idx, adapters[0], delta_w, eff_b)
        self.__dict__["_frozen_affine_cache"] = (key, entry)
        return entry

    def _apply_batched_rows(
        self, x_sub: Tensor, first_adapter: nn.Module, row_delta_w: Tensor, row_bias: Tensor | None, dtype: torch.dtype
    ) -> Tensor:
        bsz = x_sub.shape[0]
        native = x_sub.reshape(bsz, -1, self.in_channels).to(dtype)
        blocks = native.index_select(2, first_adapter.order).unflatten(
            2, (first_adapter.n_blocks, first_adapter.block_dim)
        )
        correction = torch.einsum("btgi,bgji->btgj", blocks, row_delta_w)
        if row_bias is not None:
            correction = correction - row_bias.unsqueeze(1)
        mapped = blocks - (correction + 0.0)
        return mapped.flatten(2).index_select(2, first_adapter.inverse).reshape_as(x_sub).to(x_sub.dtype)

    def _apply_day(self, x, key):
        adapter = self.maps[key]
        dtype = torch.promote_types(x.dtype, torch.float32)
        weight, bias = self._affine_blocks(adapter, dtype)
        # Gather/scatter channels as a 2-D matrix, including on single-trial batches.
        native = x.reshape(-1, self.in_channels).to(dtype)
        blocks = native.index_select(1, adapter.order).unflatten(1, (adapter.n_blocks, adapter.block_dim))
        # Apply the deviation from identity. At zero initialization the correction
        # is +0, so even a signed zero in the original neural input survives exactly.
        identity = torch.eye(adapter.block_dim, device=x.device, dtype=dtype)
        correction = torch.einsum("tbi,bji->tbj", blocks, identity - weight)
        if bias is not None:
            correction = correction - bias
        mapped = blocks - (correction + 0.0)
        return mapped.flatten(1).index_select(1, adapter.inverse).reshape_as(x).to(x.dtype)

    def forward(self, x: Tensor, day_ids: Sequence[int] | Tensor) -> Tensor:
        """Apply once per distinct selected day to [batch,...,channels], before spike padding."""
        if x.ndim < 2 or x.shape[-1] != self.in_channels or not x.is_floating_point():
            raise ValueError("Expected floating inputs with shape [batch,...,in_channels]")
        if isinstance(day_ids, Tensor):
            if day_ids.ndim != 1:
                raise ValueError("Expected one day ID per sample")
            day_ids = day_ids.tolist()
        if len(day_ids) != len(x):
            raise ValueError("Expected one day ID per sample")
        if self.mode == "none" or (self.training and self.identity_dropout == 1):
            return x
        groups = defaultdict(list)
        dropped = (torch.rand(len(x)) < self.identity_dropout).tolist() if self.training and self.identity_dropout else ()
        for i, day in enumerate(day_ids):
            key = str(index(day))
            if key in self.maps and not (dropped and dropped[i]):
                groups[key].append(i)
        if not groups:
            return x
        with torch.autocast(x.device.type, enabled=False):
            dtype = torch.promote_types(x.dtype, torch.float32)
            is_frozen_eval = (not self.training) and (not any(p.requires_grad for p in self.maps.parameters()))
            if is_frozen_eval and len(self.maps) > 0:
                key_to_idx, first_ad, table_dw, table_b = self._get_frozen_table(x.device, dtype)
                active_rows = [i for rows in groups.values() for i in rows]
                if len(active_rows) == len(x):
                    slots = torch.tensor([key_to_idx[str(index(d))] for d in day_ids], dtype=torch.long, device=x.device)
                    row_dw = table_dw.index_select(0, slots)
                    row_b = table_b.index_select(0, slots) if table_b is not None else None
                    return self._apply_batched_rows(x, first_ad, row_dw, row_b, dtype)
                active_rows.sort()
                slots = torch.tensor(
                    [key_to_idx[str(index(day_ids[i]))] for i in active_rows], dtype=torch.long, device=x.device
                )
                row_t = torch.tensor(active_rows, dtype=torch.long, device=x.device)
                row_dw = table_dw.index_select(0, slots)
                row_b = table_b.index_select(0, slots) if table_b is not None else None
                out = x.clone()
                out[row_t] = self._apply_batched_rows(x.index_select(0, row_t), first_ad, row_dw, row_b, dtype)
                return out

            if len(groups) == 1:
                key, rows = next(iter(groups.items()))
                if len(rows) == len(x):
                    return self._apply_day(x, key)
                out = x.clone()
                out[rows] = self._apply_day(x[rows], key)
                return out

            # Batched single-matrix_exp training path across K distinct active days in the batch.
            keys = list(groups.keys())
            adapters = [self.maps[k] for k in keys]
            delta_w, eff_b = self._batched_delta_and_bias(adapters, dtype)
            key_to_slot = {k: s for s, k in enumerate(keys)}
            active_rows = [i for rows in groups.values() for i in rows]
            if len(active_rows) == len(x):
                slots = torch.tensor([key_to_slot[str(index(d))] for d in day_ids], dtype=torch.long, device=x.device)
                row_dw = delta_w.index_select(0, slots)
                row_b = eff_b.index_select(0, slots) if eff_b is not None else None
                return self._apply_batched_rows(x, adapters[0], row_dw, row_b, dtype)
            active_rows.sort()
            slots = torch.tensor(
                [key_to_slot[str(index(day_ids[i]))] for i in active_rows], dtype=torch.long, device=x.device
            )
            row_t = torch.tensor(active_rows, dtype=torch.long, device=x.device)
            row_dw = delta_w.index_select(0, slots)
            row_b = eff_b.index_select(0, slots) if eff_b is not None else None
            out = x.clone()
            out[row_t] = self._apply_batched_rows(x.index_select(0, row_t), adapters[0], row_dw, row_b, dtype)
        return out

    @torch.no_grad()
    def export_effective_affine(self, day_id: int) -> tuple[Tensor, Tensor]:
        """Return native-order float32 weight and bias for torch.nn.functional.linear(x, W, b)."""
        key = str(index(day_id))
        device = self._anchor.device
        if key not in self.maps:
            return torch.eye(self.in_channels, device=device, dtype=torch.float32), torch.zeros(
                self.in_channels, device=device, dtype=torch.float32)
        adapter = self.maps[key]
        with torch.autocast(device.type, enabled=False):
            blocks, bias = self._affine_blocks(adapter, torch.float32)
            weight = torch.block_diag(*blocks).index_select(0, adapter.inverse).index_select(1, adapter.inverse)
            native_bias = weight.new_zeros(self.in_channels) if bias is None else bias.flatten()[adapter.inverse]
        return weight, native_bias

    def save(self, path: str | Path) -> None:
        """Save constructor arguments and standard state_dict in a weights-only compatible checkpoint."""
        config = dict(in_channels=self.in_channels, day_ids=self.day_ids, mode=self.mode,
                      identity_dropout=self.identity_dropout)
        torch.save({"config": config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, *, map_location: str | torch.device = "cpu") -> DayInputAlignment:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        module = cls(**checkpoint["config"]).to(map_location)
        module.load_state_dict(checkpoint["state_dict"])
        return module

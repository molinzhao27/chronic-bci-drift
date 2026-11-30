"""Compact, bit-exact HDF5 cache for Brain-to-Text '24 (T12, willett_2023_text).

Raw willett_2023_text is 6.5 GB across 63 MATLAB files (including 700 MB of unlabeled competitionHoldOut
and 4 extra feature/area slices that BIT never uses). On Colab / Google Drive, reading those files at
startup takes minutes. This module extracts BIT's exact `willett_2023_text.prepare_data.load_data` output
for train / val / test (excluding holdout) into a single lossless HDF5 file (LZF-compressed float32) that
loads in ~1-2 seconds and matches BIT's loader bit for bit.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIT = ROOT / "external" / "bit"

SPLITS = ("train", "val", "test")
BIT_T12_KWARGS = {
    "zscore_block": True,
    "zscore_day": True,
    "area_start": 0,
    "area_end": 128,
    "features": ["tx1", "spikePow"],
}


def load_raw_t12(raw_dir: Path | str, **kwargs) -> dict[str, list[dict]]:
    """Run BIT's own willett_2023_text loader with BIT's sentence-stage defaults (minus holdout)."""
    if str(BIT) not in sys.path:
        sys.path.insert(0, str(BIT))
    from data.willett_2023_text.prepare_data import load_data

    opts = {**BIT_T12_KWARGS, **kwargs}
    ds = load_data(str(raw_dir), **opts)
    ds.pop("holdout", None)
    return ds


def save_cache(ds: dict[str, list[dict]], out_path: Path | str, *, dataset: str = "willett_2023_text",
               meta: dict | None = None, compression: str | None = "lzf") -> dict:
    """Write a BIT-format {train, val, test} dataset dict into a single lossless HDF5 cache.

    Each split stores concatenated spikes `(total_bins, C)` plus `offsets` `(N + 1,)` so loading a split
    takes a single contiguous read instead of thousands of small HDF5 dataset opens.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()

    summary: dict[str, dict] = {}
    with h5py.File(tmp, "w") as f:
        f.attrs["format_version"] = 1
        f.attrs["dataset"] = dataset
        f.attrs["meta_json"] = json.dumps(meta or BIT_T12_KWARGS, sort_keys=True)
        dt_str = h5py.string_dtype(encoding="utf-8")

        for split in SPLITS:
            rows = ds[split]
            if not rows:
                raise ValueError(f"split {split!r} is empty")
            lengths = np.array([r["spikes"].shape[0] for r in rows], dtype=np.int64)
            offsets = np.zeros(len(rows) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            spikes = np.concatenate([np.asarray(r["spikes"], dtype=np.float32) for r in rows], axis=0)

            grp = f.create_group(split)
            kw = {"compression": compression} if compression else {}
            grp.create_dataset("spikes", data=spikes, chunks=(min(spikes.shape[0], 4096), spikes.shape[1]), **kw)
            grp.create_dataset("offsets", data=offsets)
            grp.create_dataset("sentence", data=np.array([str(r["sentence"]) for r in rows], dtype=object),
                               dtype=dt_str)
            grp.create_dataset("block", data=np.array([int(r["block"]) for r in rows], dtype=np.int64))
            grp.create_dataset("block_idx", data=np.array([int(r["block_idx"]) for r in rows], dtype=np.int64))
            grp.create_dataset("day_idx", data=np.array([int(r["day_idx"]) for r in rows], dtype=np.int64))
            grp.create_dataset("day", data=np.array([json.dumps(list(r["day"])) for r in rows], dtype=object),
                               dtype=dt_str)
            summary[split] = {"n_trials": len(rows), "total_bins": int(spikes.shape[0]),
                              "n_channels": int(spikes.shape[1])}

    tmp.replace(out_path)
    return {"path": str(out_path), "size_mb": round(out_path.stat().st_size / 2**20, 2),
            "dataset": dataset, "splits": summary}


def load_cache_split(grp: h5py.Group, indices: Sequence[int] | None = None) -> list[dict]:
    """Read BIT rows in the supplied order. A selection reads only its spike slices."""
    offsets = grp["offsets"][:]
    sentences = grp["sentence"].asstr()[:]
    blocks = grp["block"][:]
    block_idxs = grp["block_idx"][:]
    day_idxs = grp["day_idx"][:]
    days = grp["day"].asstr()[:]
    full_split = indices is None
    if indices is None:
        spikes = grp["spikes"][:]  # original full-split fast path
        indices = range(len(sentences))
    else:
        spikes = grp["spikes"]

    rows = []
    for i in indices:
        trial_spikes = spikes[offsets[i]:offsets[i + 1]]
        rows.append({
            "spikes": trial_spikes.astype(np.float32, copy=full_split),
            "sentence": str(sentences[i]),
            "block": int(blocks[i]),
            "day": tuple(json.loads(days[i])),
            "block_idx": np.asarray(int(block_idxs[i])),
            "day_idx": np.asarray(int(day_idxs[i])),
        })
    return rows


def load_cache(cache_path: Path | str, *, splits: Sequence[str] = SPLITS) -> dict[str, list[dict]]:
    """Read the requested groups from a BIT cache, preserving split and trial order."""
    with h5py.File(cache_path, "r") as f:
        return {split: load_cache_split(f[split]) for split in splits}


def build_t12_cache(raw_dir: Path | str, out_path: Path | str, *, compression: str | None = "lzf",
                    verify: bool = True) -> dict:
    """Load raw T12 via BIT's loader, write the compact HDF5 cache, and optionally verify bit-for-bit match."""
    ds = load_raw_t12(raw_dir)
    info = save_cache(ds, out_path, dataset="willett_2023_text", meta=BIT_T12_KWARGS, compression=compression)
    if verify:
        loaded = load_cache(out_path)
        assert_datasets_equal(ds, loaded)
        info["verified_bit_exact"] = True
    return info


def assert_datasets_equal(expected: dict[str, list[dict]], actual: dict[str, list[dict]]) -> None:
    """Assert two BIT dataset dicts match bit-for-bit on every field of every split."""
    if tuple(actual.keys()) != SPLITS:
        raise AssertionError(f"splits mismatch: expected {SPLITS}, got {tuple(actual.keys())}")
    for split in SPLITS:
        e_rows, a_rows = expected[split], actual[split]
        if len(e_rows) != len(a_rows):
            raise AssertionError(f"{split}: len {len(e_rows)} != {len(a_rows)}")
        for i, (e, a) in enumerate(zip(e_rows, a_rows)):
            if not np.array_equal(e["spikes"], a["spikes"]) or e["spikes"].dtype != a["spikes"].dtype:
                raise AssertionError(f"{split}[{i}]: spikes differ")
            for k in ("sentence", "block", "day"):
                if e[k] != a[k]:
                    raise AssertionError(f"{split}[{i}].{k}: {e[k]!r} != {a[k]!r}")
            for k in ("block_idx", "day_idx"):
                if int(e[k]) != int(a[k]):
                    raise AssertionError(f"{split}[{i}].{k}: {e[k]!r} != {a[k]!r}")

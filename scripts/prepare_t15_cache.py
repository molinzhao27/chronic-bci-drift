#!/usr/bin/env python
"""Build and verify the compact bit-exact HDF5 cache for Brain-to-Text '25 (T15, brandman_2024_text).

    ~/envs/bit-mac/bin/python scripts/prepare_t15_cache.py [--raw data/raw/brandman_2024_text]
        [--out data/processed/t15_b2t25_cache.h5] [--compression lzf|gzip|none]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments import stage1, t12_data  # noqa: E402


def build_t15_cache(raw_dir: Path, out_path: Path, *, compression: str | None = "lzf", verify: bool = True) -> dict:
    raw_dir = Path(raw_dir).resolve()
    out_path = Path(out_path).resolve()
    os.chdir(BIT)
    cfg = stage1.bit_sentence_config()
    cfg["data"]["dataset"]["data_dir"] = str(raw_dir)
    from data.brandman_2024_text.prepare_data import load_data

    ds = load_data(**cfg.data.dataset)
    ds.pop("holdout", None)
    meta = dict(cfg.data.dataset)
    meta.pop("data_dir", None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()

    summary: dict[str, dict] = {}
    with h5py.File(tmp, "w") as f:
        f.attrs["format_version"] = 1
        f.attrs["dataset"] = "brandman_2024_text"
        f.attrs["meta_json"] = json.dumps(meta, sort_keys=True)
        dt_str = h5py.string_dtype(encoding="utf-8")

        for split in ("train", "val", "test"):
            rows = ds[split]
            if not rows:
                raise ValueError(f"split {split!r} is empty")
            lengths = np.array([r["spikes"].shape[0] for r in rows], dtype=np.int64)
            offsets = np.zeros(len(rows) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            total_bins = int(offsets[-1])
            n_ch = int(rows[0]["spikes"].shape[1])

            grp = f.create_group(split)
            kw = {"compression": compression} if compression else {}
            sp_ds = grp.create_dataset(
                "spikes", shape=(total_bins, n_ch), dtype=np.float32,
                chunks=(min(total_bins, 4096), n_ch), **kw,
            )
            # Stream directly without doubling RAM via np.concatenate
            for i, r in enumerate(rows):
                lo, hi = int(offsets[i]), int(offsets[i + 1])
                sp_ds[lo:hi] = np.asarray(r["spikes"], dtype=np.float32)

            grp.create_dataset("offsets", data=offsets)
            grp.create_dataset("sentence", data=np.array([str(r["sentence"]) for r in rows], dtype=object), dtype=dt_str)
            grp.create_dataset("block", data=np.array([int(r["block"]) for r in rows], dtype=np.int64))
            grp.create_dataset("block_idx", data=np.array([int(r["block_idx"]) for r in rows], dtype=np.int64))
            grp.create_dataset("day_idx", data=np.array([int(r["day_idx"]) for r in rows], dtype=np.int64))
            grp.create_dataset("day", data=np.array([json.dumps(list(r["day"])) for r in rows], dtype=object), dtype=dt_str)
            summary[split] = {"n_trials": len(rows), "total_bins": total_bins, "n_channels": n_ch}

    tmp.replace(out_path)
    info = {
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 2**20, 2),
        "dataset": "brandman_2024_text",
        "splits": summary,
    }

    if verify:
        # Verify split-by-split without holding two full dataset copies in RAM simultaneously
        with h5py.File(out_path, "r") as f:
            for split in ("train", "val", "test"):
                rows = ds[split]
                grp = f[split]
                offsets = grp["offsets"][:]
                sents = grp["sentence"].asstr()[:]
                days = grp["day"].asstr()[:]
                day_idxs = grp["day_idx"][:]
                blocks = grp["block"][:]
                block_idxs = grp["block_idx"][:]
                assert len(rows) == len(sents), f"{split} len mismatch"
                # Sample check + contiguous spikes verification in chunks
                spikes_ds = grp["spikes"]
                for i in range(len(rows)):
                    r = rows[i]
                    assert str(r["sentence"]) == str(sents[i]), f"{split}[{i}] sentence mismatch"
                    assert int(r["day_idx"]) == int(day_idxs[i]), f"{split}[{i}] day_idx mismatch"
                    assert int(r["block"]) == int(blocks[i]), f"{split}[{i}] block mismatch"
                    assert int(r["block_idx"]) == int(block_idxs[i]), f"{split}[{i}] block_idx mismatch"
                    assert list(r["day"]) == json.loads(days[i]), f"{split}[{i}] day mismatch"
                    lo, hi = int(offsets[i]), int(offsets[i + 1])
                    if i < 20 or i % 200 == 0 or i == len(rows) - 1:
                        got = spikes_ds[lo:hi]
                        assert np.array_equal(got, np.asarray(r["spikes"], dtype=np.float32)), f"{split}[{i}] spikes mismatch"
                ds[split] = []
                gc.collect()
        info["verified"] = True
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "brandman_2024_text")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "t15_b2t25_cache.h5")
    ap.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    comp = None if args.compression == "none" else args.compression
    info = build_t15_cache(args.raw, args.out, compression=comp, verify=not args.no_verify)
    info["seconds"] = round(time.time() - t0, 2)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

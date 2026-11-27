#!/usr/bin/env python
"""Build and verify the compact bit-exact HDF5 cache for Brain-to-Text '24 (T12, willett_2023_text).

    ~/envs/bit-mac/bin/python scripts/prepare_t12_cache.py [--raw data/raw/willett_2023_text]
        [--out data/processed/t12_b2t24_cache.h5] [--compression lzf|gzip|none]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.t12_data import build_t12_cache  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "willett_2023_text")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "t12_b2t24_cache.h5")
    ap.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    comp = None if args.compression == "none" else args.compression
    info = build_t12_cache(args.raw, args.out, compression=comp, verify=not args.no_verify)
    info["seconds"] = round(time.time() - t0, 2)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

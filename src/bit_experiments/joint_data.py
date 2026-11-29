"""Freeze E4 exact-prompt exclusions and load participant-tagged BIT rows."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np

from .t12_data import SPLITS, load_cache_split
from .textmetrics import normalize

# Order also defines BIT's integer read-in indices.
DATASETS = {"t15": "brandman_2024_text", "t12": "willett_2023_text"}


def _ordered_digest(strings):
    payload = json.dumps(strings, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_decontamination_manifest(t15_ds, t12_ds) -> dict:
    """Use original, zero-based split indices and the sentences *after* BIT text preparation."""
    inputs = {"t15": t15_ds, "t12": t12_ds}
    keys, fingerprints = {}, {}
    for participant, ds in inputs.items():
        keys[participant], fingerprints[participant] = {}, {}
        for split in SPLITS:
            refs = [row["sentence"] for row in ds[split]]
            normalized = [normalize(ref) for ref in refs]
            keys[participant][split] = normalized
            fingerprints[participant][split] = {
                "references_sha256": _ordered_digest(refs),
                "normalized_keys_sha256": _ordered_digest(normalized),
            }

    original = {s: set().union(*(k[s] for k in keys.values())) for s in SPLITS}
    excluded_keys = {"train": original["val"] | original["test"], "val": original["test"], "test": set()}
    kept, counts = {}, {}
    clean = {s: set() for s in SPLITS}
    for participant, splits in keys.items():
        kept[participant], counts[participant] = {}, {}
        for split, prompts in splits.items():
            indices = [i for i, key in enumerate(prompts) if key not in excluded_keys[split]]
            kept[participant][split] = indices
            clean[split].update(prompts[i] for i in indices)
            counts[participant][split] = {
                "original": len(prompts), "kept": len(indices), "removed": len(prompts) - len(indices),
            }

    def intersections(groups):
        return {f"{a}_x_{b}": len(groups[a] & groups[b]) for a, b in combinations(SPLITS, 2)}

    after = intersections(clean)
    assert not any(after.values()), f"retained E4 splits share protected prompts: {after}"
    return {
        "version": 1,
        "datasets": DATASETS.copy(),
        "fingerprints": fingerprints,
        "kept_indices": kept,
        "audit": {
            "counts": counts,
            "union_intersections_before": intersections(original),
            "union_intersections_after": after,
            "shared_test_prompts": len(set(keys["t15"]["test"]) & set(keys["t12"]["test"])),
        },
    }


def _cache_references(cache, participant):
    if cache.attrs.get("dataset") != DATASETS[participant]:
        raise ValueError(f"{participant} cache must identify dataset {DATASETS[participant]!r}")
    return {s: [{"sentence": ref} for ref in cache[s]["sentence"].asstr()[:]] for s in SPLITS}


def manifest_from_caches(t15_cache, t12_cache) -> dict:
    """Build the manifest using only the two caches' sentence columns."""
    with h5py.File(t15_cache, "r") as t15, h5py.File(t12_cache, "r") as t12:
        return build_decontamination_manifest(_cache_references(t15, "t15"), _cache_references(t12, "t12"))


def load_joint_t15_t12(t15_cache, t12_cache, manifest_path) -> dict[str, list[dict]]:
    """Return grouped-sampler-ready rows, T15 first in train and source-ordered within each split.

    trial_id is the original index within (participant, split). day_idx remains local.
    joint_day_idx adds the full T15 day range to nonnegative T12 IDs for a shared
    post-read-in adapter. Raw-channel adapters must dispatch by dataset_name.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    result = {"train": [], "val_t15": [], "val_t12": [], "test_t15": [], "test_t12": []}
    # The raw chunk cache holds adjacent trial slices from the same compressed spike chunk.
    with (
        h5py.File(t15_cache, "r", rdcc_nbytes=32 << 20) as t15,
        h5py.File(t12_cache, "r", rdcc_nbytes=32 << 20) as t12,
    ):
        expected = build_decontamination_manifest(_cache_references(t15, "t15"), _cache_references(t12, "t12"))
        if json.dumps(manifest, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("E4 manifest does not match the ordered cache references or exact split exclusions")
        t12_offset = 1 + max(t15[s]["day_idx"][:].max(initial=-1) for s in SPLITS)
        for dataset_idx, (p, cache, offset) in enumerate((("t15", t15, 0), ("t12", t12, t12_offset))):
            for split in SPLITS:
                indices = manifest["kept_indices"][p][split]
                rows = load_cache_split(cache[split], indices)
                for trial_id, row in zip(indices, rows, strict=True):
                    local_day = int(row["day_idx"])
                    row.update(
                        trial_id=trial_id,
                        dataset_name=np.asarray(dataset_idx),
                        joint_day_idx=np.asarray(local_day + offset if local_day >= 0 else local_day),
                    )
                result["train" if split == "train" else f"{split}_{p}"].extend(rows)
    return result

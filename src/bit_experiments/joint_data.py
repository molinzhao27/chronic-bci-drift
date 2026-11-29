"""Freeze E4 exact-prompt exclusions and load participant-tagged BIT rows."""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
JOINT = "joint_t15_t12"
DATASET_CHOICES = (*DATASETS.values(), *DATASETS, JOINT)
DEFAULT_MANIFEST = ROOT / "configs/e4_joint_manifest.json"
DEFAULT_CACHES = {"t15": ROOT / "data/processed/t15_b2t25_cache.h5",
                  "t12": ROOT / "data/processed/t12_b2t24_cache.h5"}


def add_e4_arguments(parser):
    parser.add_argument("--joint-manifest", type=Path, default=argparse.SUPPRESS,
                        help="frozen E4 selection (default: configs/e4_joint_manifest.json)")
    parser.add_argument("--t15-cache", type=Path, default=argparse.SUPPRESS,
                        help="default: data/processed/t15_b2t25_cache.h5")
    parser.add_argument("--t12-cache", type=Path, default=argparse.SUPPRESS,
                        help="default: data/processed/t12_b2t24_cache.h5")
    parser.add_argument("--e4-decontaminated", action="store_true", default=argparse.SUPPRESS,
                        help="use the frozen E4 exclusions for a single-participant control")


def manifest_path(args):
    return ROOT / getattr(args, "joint_manifest", DEFAULT_MANIFEST)


def manifest_digest(path):
    canonical = json.dumps(json.loads(Path(path).read_text()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_ctc_init(init, digest, *, require_joint=False):
    """Return True for manifest-matched supervised weights, False for SSL or scratch."""
    if init is None:
        return False
    path = init / "meta.json"
    meta = json.loads(path.read_text()) if path.is_file() else {}
    run = meta.get("run", meta) if isinstance(meta, dict) else None
    if not isinstance(run, dict):
        raise ValueError(f"{path}: expected checkpoint provenance metadata")
    if digest and run.get("manifest_sha256") == digest and run.get("e4_decontaminated") is True:
        if require_joint and run.get("dataset") != JOINT:
            raise ValueError(f"{init}: supervised joint initialization requires training on {JOINT}")
        return True

    # The original SSL exporter predates meta.json. Recognize its canonical core
    # directory or its export record. A basename alone is not proof of provenance.
    legacy_core = init.resolve() == (ROOT / "checkpoints/ssl_human/BEST_core").resolve()
    if not legacy_core and init.name == "BEST_core" and (init / "core.json").is_file():
        export = json.loads((init / "core.json").read_text())
        metrics = init / "metrics.json"
        legacy_core = (set(export.get("removed", {})) == {"encoder.bin", "decoder.bin", "model.safetensors"}
                       and metrics.is_file() and "r2_masked" in json.loads(metrics.read_text()))
    labels = run.get("supervised_labels")
    declared_ssl = run.get("stage") in ("ssl", "ssl_pretraining") and type(labels) is int and labels == 0
    supervised_files = ("align_head.pt", "projector.bin", "ctc_head.bin", "subword_vocab.json",
                        "day_adapter.bin", "temporal_frontend.bin")
    if (((legacy_core and not path.exists()) or declared_ssl) and (init / "encoder.bin").is_file()
            and "tokenizer" not in run and not any((init / f).exists() for f in supervised_files)):
        return False
    raise ValueError(f"{init}: initialization requires an SSL-only checkpoint or the same frozen E4 manifest")


def bit_dataset_name(dataset):
    # Both native read-ins are present in BIT's T15 sentence config.
    return DATASETS["t15"] if dataset == JOINT else DATASETS.get(dataset, dataset)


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


def _selected_rows(cache, participant, split, indices, day_offset):
    rows = load_cache_split(cache[split], indices)
    dataset_idx = tuple(DATASETS).index(participant)
    for trial_id, row in zip(indices, rows, strict=True):
        local_day = int(row["day_idx"])
        row.update(trial_id=trial_id, dataset_name=np.asarray(dataset_idx),
                   joint_day_idx=np.asarray(local_day + day_offset if local_day >= 0 else local_day))
    return rows


def _load_joint(t15_cache, t12_cache, manifest_path, include_test, limit):
    """Verify the full union audit on metadata; only read features for selected trials."""
    manifest = json.loads(Path(manifest_path).read_text())
    result = {"train": []}
    day_counts = {}
    # The raw chunk cache holds adjacent trial slices from the same compressed spike chunk.
    with (
        h5py.File(t15_cache, "r", rdcc_nbytes=32 << 20) as t15,
        h5py.File(t12_cache, "r", rdcc_nbytes=32 << 20) as t12,
    ):
        expected = build_decontamination_manifest(_cache_references(t15, "t15"), _cache_references(t12, "t12"))
        if manifest != expected:
            raise ValueError("E4 manifest does not match the ordered cache references or exact split exclusions")
        for p, cache in (("t15", t15), ("t12", t12)):
            day_counts[p] = max(1, 1 + max(int(cache[s]["day_idx"][:].max(initial=-1)) for s in SPLITS))
            offset = day_counts["t15"] if p == "t12" else 0
            for split in SPLITS if include_test else ("train", "val"):
                indices = manifest["kept_indices"][p][split][:limit]
                key = split if split == "train" else f"{split}_{p}"
                result.setdefault(key, []).extend(_selected_rows(cache, p, split, indices, offset))
    return result, day_counts


def load_joint_t15_t12(t15_cache, t12_cache, manifest_path) -> dict[str, list[dict]]:
    """Read all audited splits with original trial IDs, local days and disjoint joint day IDs."""
    return _load_joint(t15_cache, t12_cache, manifest_path, True, None)[0]


def load_training_splits(args, dataset, saved_days=None):
    """Controls apply the frozen union manifest to their own cache, verifying ordered references."""
    path = manifest_path(args)
    include_test = not getattr(args, "val_only", False)
    if dataset == JOINT:
        if getattr(args, "dataset_cache", None):
            raise ValueError("use --t15-cache and --t12-cache for joint_t15_t12")
        return _load_joint(ROOT / getattr(args, "t15_cache", DEFAULT_CACHES["t15"]),
                           ROOT / getattr(args, "t12_cache", DEFAULT_CACHES["t12"]), path, include_test, args.limit)

    participant = next(p for p, name in DATASETS.items() if name == bit_dataset_name(dataset))
    cache_path = getattr(args, "dataset_cache", None) or getattr(args, f"{participant}_cache", DEFAULT_CACHES[participant])
    manifest = json.loads(path.read_text())
    splits = SPLITS if include_test else ("train", "val")
    counts = dict(saved_days or {})
    rows = {}
    with h5py.File(ROOT / cache_path, "r", rdcc_nbytes=32 << 20) as cache:
        if cache.attrs.get("dataset") != DATASETS[participant]:
            raise ValueError(f"incorrect E4 cache for {participant}")
        counts.setdefault(participant, max(1, 1 + max(int(cache[s]["day_idx"][:].max(initial=-1)) for s in splits)))
        offset = counts.get("t15", 0) if participant == "t12" else 0
        for split in splits:
            refs = cache[split]["sentence"].asstr()[:].tolist()
            indices = manifest["kept_indices"][participant][split]
            audit = manifest["audit"]["counts"][participant][split]
            if (manifest["fingerprints"][participant][split]["references_sha256"] != _ordered_digest(refs)
                    or len(refs) != audit["original"] or len(indices) != audit["kept"]
                    or indices != sorted(set(indices)) or any(i < 0 or i >= len(refs) for i in indices)):
                raise ValueError(f"E4 manifest or ordered cache references differ for {participant}/{split}")
            rows[split] = _selected_rows(cache, participant, split, indices[:args.limit], offset)
    return rows, counts

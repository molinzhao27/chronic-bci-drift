#!/usr/bin/env python
"""Build train and validation word intervals from a split-matched scratch CTC model.

The default uses historical days. Pass --all-days for the full train/val calendar.
The JSON sidecar records the day manifest, both index hashes, the CTC checkpoint
SHA-256 and the alignment NPZ SHA-256.
With --train-ids-manifest, fit on inner_train, select on cal_select, and
align /train only unless --include-val is explicitly requested.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import ctc_recal as ctc  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import mechinterp, phoneme_frames  # noqa: E402
from bit_experiments.fettuccine_streaming import NEURAL_TO_MIC_OFFSET_NONFINAL_MS  # noqa: E402
from bit_experiments.textmetrics import normalize  # noqa: E402

LEGACY_CORE_SHA = "c24160eb5383cc7809fd7d63051ea0e45bee37072ad8028a6b657a130058db7b"
LEAKED_ALIGNMENT_PREFIXES = ("f4c4b15b8510",)
FRAME_BINS_BY_BACKBONE = {"gru_phoneme_ctc": 4, "bit_phoneme_ctc": 5}
HISTORICAL_MAX_DAY = {("brandman_2024_text", 512): 33, ("willett_2023_text", 256): 15}
BIN_MS = 20
DILATE_MS = 100
DEFAULT_OVERLAP_CSV = ROOT / "results/mechinterp/phase0/wairagkar_overlap_trials.csv"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_alignment_paths(path: Path) -> tuple[Path, Path]:
    p = Path(path)
    if p.suffix == ".npz":
        return p, p.with_suffix(".json")
    if p.suffix == ".json":
        return p.with_suffix(".npz"), p
    return p.with_suffix(".npz"), p.with_suffix(".json")


def build_manifest(
    train: fd.CacheSplit,
    val: fd.CacheSplit,
    pretrain_max_day: int | None = None,
    heldout_dates: list[str] | None = None,
    all_days: bool = False,
) -> dict:
    if not all_days and pretrain_max_day is None and heldout_dates is None and train.dataset == "willett_2023_text":
        pretrain_max_day = 15
    return fd.manifest(train, val, pretrain_max_day, heldout_dates, all_days=all_days)


def verify_ctc_checkpoint(
    ckpt_path: Path,
    ckpt: dict,
    split: dict,
    *,
    dataset: str,
    in_channels: int,
    pretrain_max_day: int | None = None,
    all_days: bool = False,
) -> tuple[str, dict]:
    """Hard-verify that a CTC checkpoint was trained from scratch strictly on historical days."""
    p_str = str(ckpt_path)
    if "stage1_ctc" in p_str or "BEST_core" in p_str or any(pref in p_str for pref in LEAKED_ALIGNMENT_PREFIXES):
        raise ValueError(f"Refusing potentially leaked CTC checkpoint path: {ckpt_path}")
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} is missing 'model' weights")
    run = ckpt.get("run")
    if not isinstance(run, dict):
        raise ValueError(f"Checkpoint {ckpt_path} is missing required 'run' provenance metadata")

    # Cross-check sibling run.json if present.
    sibling_run = ckpt_path.parent / "run.json"
    if sibling_run.exists():
        disk_run = json.loads(sibling_run.read_text(encoding="utf-8"))
        if disk_run.get("provenance") != run.get("provenance"):
            raise ValueError(f"Checkpoint provenance disagrees with sibling {sibling_run}")

    prov = run.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError(f"Checkpoint {ckpt_path} has no provenance dictionary")
    if prov.get("scope") != "past_only_from_scratch":
        raise ValueError(
            f"Refusing non-scratch/non-historical CTC checkpoint: scope={prov.get('scope')!r} "
            "(expected 'past_only_from_scratch')"
        )
    if prov.get("init") not in (None, "none"):
        raise ValueError(
            f"Refusing initialized CTC checkpoint: init={prov.get('init')!r} (expected None/'none')"
        )
    if prov.get("encoder_sha256") == LEGACY_CORE_SHA:
        raise ValueError("Refusing BEST_core SSL-initialized CTC checkpoint (future-session leakage)")

    backbone = run.get("backbone")
    if backbone not in ctc.BACKBONES:
        raise ValueError(f"Unsupported CTC backbone in checkpoint: {backbone!r}")
    if run.get("dataset") != dataset:
        raise ValueError(f"Checkpoint dataset {run.get('dataset')!r} != cache dataset {dataset!r}")
    if int(run.get("in_channels", -1)) != int(in_channels):
        raise ValueError(f"Checkpoint in_channels {run.get('in_channels')} != cache in_channels {in_channels}")

    ckpt_manifest = ckpt.get("manifest") or run.get("manifest")
    if not isinstance(ckpt_manifest, dict):
        raise ValueError(f"Checkpoint {ckpt_path} is missing chronological 'manifest'")
    for key in ("train_index_sha256", "val_index_sha256", "dates"):
        if ckpt_manifest.get(key) != split.get(key):
            raise ValueError(f"Checkpoint manifest {key!r} does not match cache manifest")
    ckpt_past = list(ckpt_manifest.get("past") or [])
    ckpt_future = ckpt_manifest.get("future")
    if (not ckpt_past or not isinstance(ckpt_future, list)
            or (not ckpt_future) != all_days or (ckpt_future and max(ckpt_past) >= min(ckpt_future))):
        raise ValueError(f"Checkpoint manifest has invalid chronological past/future split: {ckpt_past} vs {ckpt_future}")
    if ckpt_past != list(split["past"]):
        raise ValueError(
            f"Checkpoint past days {ckpt_past} != requested historical past days {split['past']}"
        )
    if "manifest" in run and run["manifest"] != ckpt_manifest:
        raise ValueError("Checkpoint manifest disagrees with its training run")
    if "block_split_sha256" in split:
        if (backbone != "gru_phoneme_ctc" or ckpt_manifest != split or run.get("manifest") != split
                or run.get("n_train") != split["n_inner_train"] or run.get("n_val") != split["n_cal_select"]
                or any(prov.get(k) != v for k, v in block_provenance(split).items())):
            raise ValueError("CTC checkpoint does not match Wave 7 training and selection provenance")
    max_past = max(ckpt_past)
    if all_days and (split["future"] != [] or ckpt_past != sorted(map(int, split["dates"]))):
        raise ValueError("All-days CTC checkpoint must cover every train/val day")
    if (not all_days and dataset == "brandman_2024_text" and max_past > 33
            and (pretrain_max_day is None or pretrain_max_day <= 33)):
        raise ValueError(f"Refusing T15 CTC checkpoint with max(past)={max_past} > 33")
    return backbone, run


def block_provenance(split):
    return dict(train_ids_sha256=split["train_ids_sha256"], split_sha256=split["block_split_sha256"],
                selection_split="cal_select")


def verify_block_alignments(meta, split):
    expected = block_provenance(split)
    provenance = meta.get("ctc_provenance")
    if (meta.get("manifest") != split or meta.get("backbone") != "gru_phoneme_ctc"
            or meta.get("aligner_ckpt_sha256") != meta.get("ctc_checkpoint_sha256")
            or not isinstance(provenance, dict) or provenance.get("scope") != "past_only_from_scratch"
            or provenance.get("init") not in (None, "none")
            or any(meta.get(k) != v or provenance.get(k) != v for k, v in expected.items())):
        raise ValueError("Wave 7 requires scratch GRU alignments from the same block split and cal_select")


def load_and_verify_alignments(
    align_path: Path,
    expected_manifest: dict,
    *,
    split_objs: dict[str, fd.CacheSplit] | None = None,
) -> tuple[dict[str, dict[int, list[tuple[int, int]] | None]], dict]:
    """Load historical alignment cache and hard-verify scope, manifest, and SHA-256."""
    npz_path, json_path = resolve_alignment_paths(align_path)
    for p in (Path(align_path), npz_path, json_path):
        if any(pref in p.name or pref in str(p) for pref in LEAKED_ALIGNMENT_PREFIXES):
            raise ValueError(f"Refusing leaked 45-day phoneme_frames alignment cache: {p}")
    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Alignment cache files not found: {npz_path} / {json_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta.get("scope") != "past_only_from_scratch":
        raise ValueError(
            f"Refusing alignment cache with scope={meta.get('scope')!r} (expected 'past_only_from_scratch')"
        )
    if meta.get("init") not in (None, "none"):
        raise ValueError(f"Refusing alignment cache with init={meta.get('init')!r} (expected 'none')")
    expected_max_day = max(expected_manifest["past"])
    if int(meta.get("pretrain_max_day", -1)) != expected_max_day:
        raise ValueError(
            f"Alignment cache pretrain_max_day={meta.get('pretrain_max_day')} != expected {expected_max_day}"
        )
    meta_manifest = meta.get("manifest")
    if not isinstance(meta_manifest, dict):
        raise ValueError("Alignment cache metadata missing manifest dict")
    if "block_split_sha256" in expected_manifest:
        verify_block_alignments(meta, expected_manifest)
    for key in ("train_index_sha256", "val_index_sha256", "dates"):
        if meta_manifest.get(key) != expected_manifest.get(key):
            raise ValueError(f"Alignment cache manifest mismatch on {key!r}")
    if meta_manifest.get("past") != expected_manifest.get("past"):
        raise ValueError("Alignment cache manifest 'past' days do not match current chronological split")
    meta_future = meta_manifest.get("future")
    if not isinstance(meta_future, list) or (meta_future == []) != (expected_manifest["future"] == []):
        raise ValueError("Alignment cache manifest does not match the requested day selection")
    if meta_future == []:
        if meta_manifest["past"] != sorted(map(int, expected_manifest["dates"])):
            raise ValueError("All-days alignments must cover every train/val day")
        digest = meta.get("ctc_checkpoint_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("All-days alignment metadata is missing the source CTC checkpoint SHA-256")
    if meta_future and max(meta_manifest["past"]) >= min(meta_future):
        raise ValueError("Alignment cache manifest violates chronological past < future separation")

    expected_sha = meta.get("npz_sha256")
    if not expected_sha or any(str(expected_sha).startswith(pref) for pref in LEAKED_ALIGNMENT_PREFIXES):
        raise ValueError(f"Invalid or leaked npz_sha256 in alignment metadata: {expected_sha!r}")
    actual_sha = file_sha256(npz_path)
    if any(actual_sha.startswith(pref) for pref in LEAKED_ALIGNMENT_PREFIXES):
        raise ValueError(f"Refusing leaked alignment cache SHA-256: {actual_sha}")
    if actual_sha != expected_sha:
        raise ValueError(f"Alignment cache npz_sha256 mismatch: disk={actual_sha} != meta={expected_sha}")

    past_set = set(expected_manifest["past"])
    out: dict[str, dict[int, list[tuple[int, int]] | None]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        names = ("train", "val")
        if "block_split_sha256" in expected_manifest:
            if not (split_objs and "val" in split_objs):
                names = ("train",)
            elif meta.get("aligned_val_index_sha256") != split_objs["val"].signature():
                raise ValueError("Wave 7 alignment validation index mismatch")
        for split_name in names:
            if f"{split_name}/trial_ids" not in z.files:
                raise ValueError(f"Alignment cache missing required split '{split_name}'")
            trial_ids = z[f"{split_name}/trial_ids"].tolist()
            days = z[f"{split_name}/days"].tolist()
            n_bins_arr = z[f"{split_name}/n_bins"].tolist()
            flat_iv = z[f"{split_name}/word_intervals_ms"]
            iv_offs = z[f"{split_name}/word_intervals_offsets"]
            iv_valid = z[f"{split_name}/word_intervals_valid"]
            sentences = z[f"{split_name}/sentences"].tolist()

            if (len(iv_offs) != len(trial_ids) + 1 or iv_offs[0] != 0 or iv_offs[-1] != len(flat_iv)
                    or np.any(np.diff(iv_offs) < 0) or len(iv_valid) != len(trial_ids)):
                raise ValueError(f"Invalid alignment offsets for '{split_name}'")
            if any(int(d) not in past_set for d in days):
                raise ValueError(f"Alignment cache split '{split_name}' contains future days outside manifest['past']")

            split_map: dict[int, list[tuple[int, int]] | None] = {}
            split_obj = split_objs.get(split_name) if split_objs else None
            if split_obj is not None:
                expected_ids = split_obj.indices(expected_manifest["past"])
                if sorted(trial_ids) != expected_ids or days != split_obj.days[trial_ids].tolist():
                    raise ValueError(f"Alignment {split_name} trial IDs or recording days differ from cache")
            for pos, tid in enumerate(trial_ids):
                tid_i = int(tid)
                if split_obj is not None:
                    ref_norm = normalize(split_obj.reference(tid_i))
                    if normalize(str(sentences[pos])) != ref_norm:
                        raise ValueError(
                            f"Alignment sentence mismatch on {split_name}[{tid_i}]: "
                            f"{sentences[pos]!r} vs cache {ref_norm!r}"
                        )
                    cache_bins = int(split_obj.offsets[tid_i + 1] - split_obj.offsets[tid_i])
                    if int(n_bins_arr[pos]) != cache_bins:
                        raise ValueError(
                            f"Alignment bin count mismatch on {split_name}[{tid_i}]: "
                            f"{n_bins_arr[pos]} vs cache {cache_bins}"
                        )
                if bool(iv_valid[pos]):
                    lo, hi = int(iv_offs[pos]), int(iv_offs[pos + 1])
                    rows = flat_iv[lo:hi]
                    split_map[tid_i] = [(int(a), int(b)) for a, b in rows.tolist()]
                else:
                    split_map[tid_i] = None
            out[split_name] = split_map

    return out, meta | {"npz_path": str(npz_path), "json_path": str(json_path)}


def train_scratch_gru_ctc(
    train: fd.CacheSplit,
    val: fd.CacheSplit,
    split: dict,
    train_out: Path,
    *,
    epochs: int,
    eval_every: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    block_split: dict | None = None,
) -> Path:
    """Train a strictly historical scratch `gru_phoneme_ctc` on `split['past']` only."""
    if min(epochs, eval_every, batch_size) < 1 or seed < 0 or not 0 < lr < math.inf:
        raise ValueError("Invalid scratch GRU training settings")
    train_out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    provenance = dict(scope="past_only_from_scratch", init=None)
    if block_split is None:
        train_ids, val_ids = train.indices(split["past"]), val.indices(split["past"])
    else:
        train_ids, val_ids = block_split["inner_train_ids"], block_split["cal_select_ids"]
        val = train
        provenance.update(block_provenance(split))
    targets = ctc.PhonemeTargets()
    info = dict(
        backbone="gru_phoneme_ctc",
        dataset=train.dataset,
        in_channels=train.in_channels,
        manifest=split,
        n_train=len(train_ids),
        n_val=len(val_ids),
        seed=seed,
        lr=lr,
        batch_size=batch_size,
        eval_every=eval_every,
        vocab=targets.tokenizer.to_dict(),
        provenance=provenance,
        versions=dict(torch=str(torch.__version__)),
    )
    model = ctc.CTCRecal("gru_phoneme_ctc", train.dataset, init=None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    fd.write_json(train_out / "run.json", {**info, "requested_epochs": epochs, "device": str(device)})
    targets.get(train, train_ids)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        torch.manual_seed(seed + epoch)
        order = np.random.default_rng([seed, epoch]).permutation(train_ids).tolist()
        loss_sum = tokens = steps = 0
        for lo in range(0, len(order), batch_size):
            batch = order[lo : lo + batch_size]
            loss, n = ctc.train_batch(model, optimizer, [train.spikes(i) for i in batch], targets.get(train, batch))
            loss_sum += loss * n
            tokens += n
            steps += int(n > 0)
        if not steps:
            raise ValueError("No alignable phoneme sequences in historical training data")
        record = dict(epoch=epoch, loss=loss_sum / tokens, steps=steps, tokens=tokens)
        improved = False
        if epoch % eval_every == 0 or epoch == epochs:
            rows = ctc.hypotheses(model, val, val_ids, batch_size, targets.tokenizer)
            record["val"] = ctc.metrics(targets.score(val, rows))
            improved = best is None or record["val"]["per"] < best["val"]["per"]
        if improved:
            best = dict(
                epoch=epoch,
                run=info,
                val=record["val"],
                manifest=split,
                model={k: w.detach().to("cpu", copy=True) for k, w in model.decoder.state_dict().items()},
            )
        history.append(record)
        fd.save_checkpoint(
            train_out / "LAST.pt",
            dict(
                epoch=epoch,
                run=info,
                model=model.decoder.state_dict(),
                optimizer=optimizer.state_dict(),
                best=best,
                history=history,
            ),
        )
        if improved:
            fd.save_checkpoint(train_out / "BEST.pt", best)
        print(f"[ctc-train] {json.dumps(record)}", flush=True)
    fd.write_json(
        train_out / "summary.json",
        dict(
            backbone="gru_phoneme_ctc",
            dataset=train.dataset,
            in_channels=train.in_channels,
            epochs=len(history),
            n_train=len(train_ids),
            n_val=len(val_ids),
            val=best["val"],
            best_epoch=best["epoch"],
            provenance=info["provenance"],
            future_days=split["future"],
        ),
    )
    return train_out / "BEST.pt"


@torch.no_grad()
def extract_split_alignments(
    model: ctc.CTCRecal,
    split_obj: fd.CacheSplit,
    indices: list[int],
    targets: ctc.PhonemeTargets,
    *,
    frame_bins: int,
    margin: int,
    batch_size: int,
    score: bool = True,
) -> dict:
    """Run CTC forced alignment + word_frames strictly on `indices` (past days only)."""
    model.eval()
    frame_ms = frame_bins * BIN_MS
    phoneme_seqs = targets.get(split_obj, indices)

    trial_ids: list[int] = []
    days: list[int] = []
    n_bins_list: list[int] = []
    sentences: list[str] = []
    labels_rows: list[np.ndarray] = []
    tokens_rows: list[np.ndarray] = []
    phonemes_rows: list[np.ndarray] = []
    intervals_rows: list[np.ndarray] = []
    intervals_valid: list[bool] = []
    hyp_rows: list[dict] = []

    aligned_count = 0
    exact_word_count = 0
    first_onsets_ms: list[int] = []
    word_durs_ms: list[int] = []

    for lo in range(0, len(indices), batch_size):
        batch_ids = indices[lo : lo + batch_size]
        batch_ph = phoneme_seqs[lo : lo + batch_size]
        spikes = [split_obj.spikes(i) for i in batch_ids]
        logp, frames = model(spikes)
        greedy = ctc.greedy_confidence(logp, frames) if score else None
        logp_cpu = logp.cpu().numpy()
        frames_cpu = frames.cpu().tolist()

        for b, (tid, ph, n_fr) in enumerate(zip(batch_ids, batch_ph, frames_cpu, strict=True)):
            tid_i = int(tid)
            day_i = int(split_obj.days[tid_i])
            n_bins = int(split_obj.offsets[tid_i + 1] - split_obj.offsets[tid_i])
            ref = split_obj.reference(tid_i)
            ref_words = normalize(ref).split()

            if greedy is not None:
                hyp_rows.append(dict(day=day_i, trial_id=tid_i, hyp=targets.tokenizer.decode(greedy[b][0])))

            lp_np = logp_cpu[b, :n_fr]
            lab, tok, ok = phoneme_frames.align(lp_np, ph, margin=margin)
            if ok:
                aligned_count += 1
                wf = mechinterp.word_frames(tok, ph) if len(ph) else []
            else:
                wf = []

            if ok and len(ref_words) > 0 and len(wf) == len(ref_words) and all(len(f) > 0 for f in wf):
                iv = np.array(
                    [[int(f.min()) * frame_ms, (int(f.max()) + 1) * frame_ms] for f in wf],
                    dtype=np.int32,
                )
                exact = True
                exact_word_count += 1
                first_onsets_ms.append(int(iv[0, 0]))
                word_durs_ms.extend((iv[:, 1] - iv[:, 0]).tolist())
            else:
                iv = np.zeros((0, 2), dtype=np.int32)
                exact = False

            trial_ids.append(tid_i)
            days.append(day_i)
            n_bins_list.append(n_bins)
            sentences.append(ref)
            labels_rows.append(lab)
            tokens_rows.append(tok)
            phonemes_rows.append(np.asarray(ph, dtype=np.int16))
            intervals_rows.append(iv)
            intervals_valid.append(exact)

    per_metrics = ctc.metrics(targets.score(split_obj, hyp_rows)) if hyp_rows else dict(per=None, trials=0)
    stats = dict(
        n_trials=len(indices),
        aligned_trials=aligned_count,
        exact_word_interval_trials=exact_word_count,
        exact_word_interval_frac=exact_word_count / len(indices) if indices else 0.0,
        ctc_per=per_metrics.get("per"),
        median_first_onset_ms=float(np.median(first_onsets_ms)) if first_onsets_ms else None,
        median_word_dur_ms=float(np.median(word_durs_ms)) if word_durs_ms else None,
    )
    return dict(
        trial_ids=np.asarray(trial_ids, dtype=np.int64),
        days=np.asarray(days, dtype=np.int64),
        n_bins=np.asarray(n_bins_list, dtype=np.int64),
        sentences=sentences,
        labels=labels_rows,
        tokens=tokens_rows,
        phonemes=phonemes_rows,
        intervals=intervals_rows,
        intervals_valid=np.asarray(intervals_valid, dtype=bool),
        stats=stats,
    )


def pack_intervals(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([r.shape[0] for r in rows])
    nonempty = [r.astype(np.int32, copy=False) for r in rows if r.shape[0] > 0]
    flat = np.concatenate(nonempty, axis=0) if nonempty else np.zeros((0, 2), dtype=np.int32)
    return flat, offsets


def validate_day25(
    train_data: dict,
    *,
    day25_mic_json: Path | None = None,
    day25_overlap_csv: Path | None = None,
) -> dict:
    """Validate day-25 historical alignments (and cross-check against mic word timings if supplied)."""
    by_tid: dict[int, tuple[int, np.ndarray, bool, str]] = {}
    d25_onsets: list[int] = []
    d25_durs: list[int] = []
    d25_total = 0
    d25_exact = 0
    for pos, tid in enumerate(train_data["trial_ids"].tolist()):
        day = int(train_data["days"][pos])
        valid = bool(train_data["intervals_valid"][pos])
        iv = train_data["intervals"][pos]
        sent = train_data["sentences"][pos]
        by_tid[int(tid)] = (day, iv, valid, sent)
        if day == 25:
            d25_total += 1
            if valid and len(iv) > 0:
                d25_exact += 1
                d25_onsets.append(int(iv[0, 0]))
                d25_durs.extend((iv[:, 1] - iv[:, 0]).tolist())

    report: dict = dict(
        day25_train_trials=d25_total,
        day25_exact_word_trials=d25_exact,
        day25_median_first_onset_ms=float(np.median(d25_onsets)) if d25_onsets else None,
        day25_median_word_dur_ms=float(np.median(d25_durs)) if d25_durs else None,
        reference_neural_to_mic_nonfinal_lead_ms=NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
    )
    if day25_mic_json is None:
        return report

    mic_raw = json.loads(Path(day25_mic_json).read_text(encoding="utf-8"))
    if isinstance(mic_raw, dict) and "t15_day025" in mic_raw:
        speech = {int(t["i"]): t for t in mic_raw["t15_day025"]}
    elif isinstance(mic_raw, list):
        speech = {int(t["i"]): t for t in mic_raw}
    else:
        raise ValueError(f"Unrecognized --day25-mic-json schema in {day25_mic_json}")

    overlap_path = day25_overlap_csv or DEFAULT_OVERLAP_CSV
    if not overlap_path.exists():
        raise FileNotFoundError(f"Day-25 overlap CSV not found: {overlap_path}")

    with overlap_path.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("w_session") == "t15_day025" and r.get("bit_split") == "train"]

    on_errs: list[float] = []
    off_errs: list[float] = []
    off_errs_nonfinal: list[float] = []
    off_errs_final: list[float] = []
    centre_hits: list[bool] = []
    matched_trials = 0
    skipped_trials = 0

    for r in rows:
        tid = int(r["bit_index"])
        w_idx = int(r["w_index"])
        off_10ms = int(r["b2t_start_before_w_10ms"])
        if tid not in by_tid or w_idx not in speech:
            skipped_trials += 1
            continue
        _, iv, valid, _ = by_tid[tid]
        mic = np.asarray(speech[w_idx]["word_indices"], dtype=np.int64)
        if not valid or len(iv) != len(mic) or len(mic) == 0:
            skipped_trials += 1
            continue
        matched_trials += 1
        m_on = (mic[:, 0] + off_10ms) * 10
        m_off = (mic[:, 1] + off_10ms) * 10
        n = len(mic)
        for k in range(n):
            a_on, a_off = int(iv[k, 0]), int(iv[k, 1])
            oe = float(a_on - int(m_on[k]))
            fe = float(a_off - int(m_off[k]))
            centre = 0.5 * (a_on + a_off)
            in_dil = bool(int(m_on[k]) - DILATE_MS <= centre < int(m_off[k]) + DILATE_MS)
            on_errs.append(oe)
            off_errs.append(fe)
            if k == n - 1 and n > 1:
                off_errs_final.append(fe)
            else:
                off_errs_nonfinal.append(fe)
            centre_hits.append(in_dil)

    report["mic_crosscheck"] = dict(
        mic_json=str(day25_mic_json),
        overlap_csv=str(overlap_path),
        matched_trials=matched_trials,
        skipped_trials=skipped_trials,
        n_words=len(on_errs),
        median_onset_signed_ms=float(np.median(on_errs)) if on_errs else None,
        median_abs_onset_ms=float(np.median(np.abs(on_errs))) if on_errs else None,
        median_offset_signed_ms=float(np.median(off_errs)) if off_errs else None,
        median_abs_offset_ms=float(np.median(np.abs(off_errs))) if off_errs else None,
        median_offset_nonfinal_signed_ms=float(np.median(off_errs_nonfinal)) if off_errs_nonfinal else None,
        median_offset_final_signed_ms=float(np.median(off_errs_final)) if off_errs_final else None,
        centre_in_dilated_rate=float(np.mean(centre_hits)) if centre_hits else None,
        dilate_ms=DILATE_MS,
    )
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--out", type=Path, required=True, help="Output prefix (writes <out>.npz and <out>.json)")
    p.add_argument("--ctc-checkpoint", type=Path, default=None, help="Historical scratch CTC BEST.pt (or run dir)")
    p.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Train a scratch gru_phoneme_ctc strictly on split['past'] if --ctc-checkpoint is omitted/missing",
    )
    p.add_argument("--train-out", type=Path, default=None, help="Directory to store scratch GRU CTC if trained")
    p.add_argument("--train-ids-manifest", type=Path,
                   help="Frozen Wave 7 /train split. Train a scratch GRU unless --ctc-checkpoint is supplied")
    p.add_argument("--include-val", action="store_true", help="Also force-align /val after Wave 7 selection")
    p.add_argument("--train-epochs", type=int, default=150)
    p.add_argument("--train-eval-every", type=int, default=10)
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--train-lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    fd.split_arguments(p, select_days=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--margin", type=int, default=2, help="Blank frame margin for phoneme_frames.align")
    p.add_argument("--day25-mic-json", type=Path, default=None, help="Optional Wairagkar day025_speech.json")
    p.add_argument("--day25-overlap-csv", type=Path, default=None, help="Optional wairagkar_overlap_trials.csv")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def run(args: argparse.Namespace) -> dict:
    if args.split == "test" or args.allow_test:
        raise ValueError("Historical alignment builder strictly enforces --val-only and never touches test")
    if args.batch_size < 1 or args.margin < 0:
        raise ValueError("Expected positive --batch-size and nonnegative --margin")

    out_npz, out_json = resolve_alignment_paths(args.out)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.perf_counter()

    with h5py.File(args.cache, "r") as cache:
        train = fd.CacheSplit(cache, "train", allow_test=False)
        block_split = None
        if args.train_ids_manifest is not None:
            import build_wave7_block_split as wave7

            if args.pretrain_max_day is not None or args.heldout_dates is not None:
                raise ValueError("--train-ids-manifest requires all days")
            block_split = wave7.load_manifest(args.train_ids_manifest, train)
            split = wave7.training_manifest(train, block_split)
            val = train
        else:
            val = fd.CacheSplit(cache, "val", allow_test=False)
            split = build_manifest(
                train, val, pretrain_max_day=args.pretrain_max_day,
                heldout_dates=args.heldout_dates.split(",") if args.heldout_dates is not None else None,
                all_days=args.all_days,
            )
        if device.type == "cuda":
            train.preload()
            val.preload()

        ckpt_path = args.ctc_checkpoint
        if ckpt_path is not None and ckpt_path.is_dir():
            ckpt_path = ckpt_path / "BEST.pt"

        if ckpt_path is None or not ckpt_path.exists():
            if not args.train_if_missing and not (block_split is not None and ckpt_path is None):
                raise FileNotFoundError(
                    f"CTC checkpoint missing ({ckpt_path}); supply a scratch historical --ctc-checkpoint "
                    "or pass --train-if-missing"
                )
            train_out = args.train_out or (out_npz.parent / f"{out_npz.stem}_gru_ctc")
            ckpt_path = train_scratch_gru_ctc(
                train,
                val,
                split,
                train_out,
                epochs=args.train_epochs,
                eval_every=args.train_eval_every,
                batch_size=args.train_batch_size,
                lr=args.train_lr,
                seed=args.seed,
                device=device,
                block_split=block_split,
            )

        ckpt, ckpt_sha = fd.load_checkpoint(ckpt_path)
        backbone, ckpt_run = verify_ctc_checkpoint(
            ckpt_path,
            ckpt,
            split,
            dataset=train.dataset,
            in_channels=train.in_channels,
            pretrain_max_day=args.pretrain_max_day,
            all_days=args.all_days or block_split is not None,
        )
        frame_bins = FRAME_BINS_BY_BACKBONE[backbone]
        frame_ms = frame_bins * BIN_MS

        model = ctc.CTCRecal(backbone, train.dataset, init=None)
        model.decoder.load_state_dict(ckpt["model"])
        model.configure("zero_shot")
        model.to(device).eval()

        targets = ctc.PhonemeTargets()
        train_ids = train.indices(split["past"])
        if block_split is not None and args.include_val:
            val = fd.CacheSplit(cache, "val", allow_test=False)
            if fd.manifest(train, val, all_days=True)["dates"] != split["dates"]:
                raise ValueError("Validation calendar differs from the Wave 7 training calendar")
        val_ids = val.indices(split["past"]) if val is not train else []
        print(
            f"[align] backbone={backbone} frame_ms={frame_ms} past_days={min(split['past'])}..{max(split['past'])} "
            f"train={len(train_ids)} val={len(val_ids)}",
            flush=True,
        )
        # Forced alignment needs every training row. Do not score confirmation
        # trials or optional official validation rows as part of this operation.
        options = dict(frame_bins=frame_bins, margin=args.margin, batch_size=args.batch_size, score=block_split is None)
        extracted = {"train": extract_split_alignments(model, train, train_ids, targets, **options)}
        if val is not train:
            extracted["val"] = extract_split_alignments(model, val, val_ids, targets, **options)

    arrays: dict[str, np.ndarray] = {}
    for s_name, data in extracted.items():
        arrays[f"{s_name}/trial_ids"] = data["trial_ids"]
        arrays[f"{s_name}/days"] = data["days"]
        arrays[f"{s_name}/n_bins"] = data["n_bins"]
        arrays[f"{s_name}/sentences"] = np.asarray(data["sentences"], dtype=str)
        arrays[f"{s_name}/word_intervals_ms"], arrays[f"{s_name}/word_intervals_offsets"] = pack_intervals(
            data["intervals"]
        )
        arrays[f"{s_name}/word_intervals_valid"] = data["intervals_valid"]
        for key in ("labels", "tokens", "phonemes"):
            arrays[f"{s_name}/{key}"], arrays[f"{s_name}/{key}_offsets"] = phoneme_frames.pack(data[key])

    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(out_npz)
    npz_sha = file_sha256(out_npz)

    day25_report = validate_day25(
        extracted["train"],
        day25_mic_json=args.day25_mic_json,
        day25_overlap_csv=args.day25_overlap_csv,
    )

    meta = dict(
        format="historical_word_alignments_v1",
        scope="past_only_from_scratch",
        init="none",
        dataset=train.dataset,
        in_channels=int(train.in_channels),
        pretrain_max_day=int(max(split["past"])),
        manifest=split,
        backbone=backbone,
        frame_bins=int(frame_bins),
        frame_ms=int(frame_ms),
        margin=int(args.margin),
        ctc_checkpoint=str(ckpt_path),
        ctc_checkpoint_sha256=ckpt_sha,
        ctc_provenance=ckpt_run["provenance"],
        npz_file=out_npz.name,
        npz_sha256=npz_sha,
        stats={k: v["stats"] for k, v in extracted.items()},
        day25_validation=day25_report,
        wall_s=float(time.perf_counter() - t0),
    )
    if block_split is not None:
        meta.update(**block_provenance(split), aligner_ckpt_sha256=ckpt_sha)
        if val is not train:
            meta["aligned_val_index_sha256"] = val.signature()
    fd.write_json(out_json, meta)
    print(f"[align] Wrote {out_npz} (sha256={npz_sha[:12]}) and {out_json}", flush=True)
    print(f"[align] stats={json.dumps(meta['stats'])}", flush=True)
    if "mic_crosscheck" in day25_report:
        print(f"[align] day25_mic={json.dumps(day25_report['mic_crosscheck'])}", flush=True)
    return meta


if __name__ == "__main__":
    run(parser().parse_args())

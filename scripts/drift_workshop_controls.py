#!/usr/bin/env python
"""Paper 2 drift controls. On pc, run python scripts/drift_workshop_controls.py --parts w1 w2 w3.

--asset-root defaults to the repository root. Uses BEST_core, the gate's T15 M0
and the T12 longitudinal_traversal M0, and past-only manifold_r{4,8}.npz
exports in shared_lie_manifold{,_t15}. If the T12 archive is absent on pc,
the runner can reconstruct M0 on days 0..5 and the manifolds on days 0..15.
Pass --t12-src and --t12-m0 to use the archived fits from a mounted directory.
Only W1 and W3 need the clinical Qwen decoder. All outputs go under --out.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import string
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path

import h5py
import lietrack_gonogo_gate as gate
import numpy as np
import torch

from bit_experiments import ctc_lm_decoder, day_adapter, subword_ctc

SEEDS = (42, 43, 44)
LM = "Qwen/Qwen2.5-0.5B"
BEAM = {"alpha": 0.6, "beta": 0.8, "beam_width": 24}
LAMBDA = 0.05
ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"t12": "willett_2023_text", "t15": "brandman_2024_text"}


def save_json(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_csv(path, rows):
    tmp = path.with_suffix(f".{os.getpid()}.csv.tmp")
    with tmp.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def with_t15_sentences(rows):
    """Read reference attributes only for explicitly selected support or evaluation rows."""
    clean = str.maketrans("", "", string.punctuation.replace("'", ""))
    result = []
    with ExitStack() as stack:
        files = {}
        for row in rows:
            if "sentence" in row:
                result.append(row)
                continue
            path = row["source"]
            if path not in files:
                files[path] = stack.enter_context(h5py.File(path))
            label = files[path][row["key"]].attrs["sentence_label"]
            if isinstance(label, bytes):
                label = label.decode()
            result.append(dict(row, sentence=label.translate(clean).lower().strip()))
    return result


def load_t15(raw, *, defer_labels=False):
    """Reproduce BIT's global val permutation before opening any selected trial group."""
    root = raw / DATASETS["t15"] / "hdf5_data_final"
    ds = {}
    sessions = sorted(p for p in root.iterdir() if p.is_dir())
    for split in ("train", "val"):
        entries = []
        for day, session in enumerate(sessions):
            date = tuple(int(x) for x in session.name.split(".")[1:4])
            path = session / f"data_{split}.hdf5"
            if path.is_file():
                with h5py.File(path) as f:
                    entries.extend((day, date, path, key) for key in f.keys())
        if split == "val":
            order = np.random.RandomState(42).permutation(len(entries))[: len(entries) // 2]
            entries = [entries[i] for i in order]
        rows = []
        with ExitStack() as stack:
            files = {}
            for day, date, path, key in entries:
                if path not in files:
                    files[path] = stack.enter_context(h5py.File(path))
                attrs = files[path][key].attrs
                rows.append(dict(day=date, day_idx=day, block=int(attrs["block_num"]) - 1,
                                 trial=int(attrs["trial_num"]), source=path, key=key))
        ds[split] = rows if defer_labels else with_t15_sentences(rows)
    return ds


def materialize(rows):
    """Bring only the selected T15 trials into RAM. T12 cache rows already hold spikes."""
    result = []
    with ExitStack() as stack:
        files = {}
        for row in rows:
            if "spikes" in row:
                result.append(row)
                continue
            path = row["source"]
            if path not in files:
                files[path] = stack.enter_context(h5py.File(path))
            features = files[path][row["key"]]["input_features"][:, :512]
            if features.shape[1] != 512:
                raise ValueError(f"Expected 256 TX + 256 SBP channels at {path}/{row['key']}")
            result.append(dict(row, spikes=features.astype(np.float32, copy=False)))
    return result


@dataclass
class SessionData:
    train: dict
    val: dict
    ordinals: np.ndarray
    model: tuple
    tok: object
    dataset_idx: int
    device: torch.device
    src: Path
    past: int
    model_path: Path | None = None

    @property
    def fit_args(self):
        return self.tok, self.dataset_idx, self.device


def load_sessions(subject, root, out, device, m0_path=None, t12_src=None, *, defer_labels=False):
    from utils.datasets import DATASET_TO_IDX

    dataset = DATASETS[subject]
    raw = root / "data/raw"
    phase = root / "results/mechinterp/phase2"
    if subject == "t15":
        ds = load_t15(raw, defer_labels=defer_labels)
        n, past = 45, 30
        src = phase / "shared_lie_manifold_t15"
    else:
        cache = root / "data/t12_b2t24_cache.h5"
        if not cache.is_file():
            cache = root / "data/processed/t12_b2t24_cache.h5"
        if cache.exists():
            ds = gate.slm.load_chronological_dataset(dataset, raw, cache)
        else:
            from bit_experiments.t12_data import load_raw_t12

            ds = load_raw_t12(raw / dataset)
        n, past = 24, 16
        src = t12_src or phase / "shared_lie_manifold"
    train, val, dates = defaultdict(list), defaultdict(list), {}
    for split, by_day in (("train", train), ("val", val)):
        for row in ds[split]:
            day = int(row["day_idx"])
            ordinal = gate.lgd.parse_day_ordinal(row["day"])
            if dates.setdefault(day, ordinal) != ordinal:
                raise ValueError(f"Inconsistent dates for {subject} day {day}")
            # The T12 cache preserves the source MATLAB trial order within block.
            row.setdefault("trial", len(by_day[day]))
            by_day[day].append(row)
    if sorted(train) != list(range(n)):
        raise ValueError(f"Expected {n} {subject} train sessions, found {sorted(train)}")
    ordinals = np.array([dates[d] for d in range(n)])
    if np.any(np.diff(ordinals) <= 0):
        raise ValueError("Session indices must follow the calendar")
    tok = subword_ctc.build_tokenizer("char")
    idx = int(DATASET_TO_IDX[dataset])
    init = root / "checkpoints/ssl_human/BEST_core"
    if m0_path is None:
        m0_path = src / "m0_ckpt.pt"
        if subject == "t12" and not m0_path.exists():
            m0_path = phase / "longitudinal_traversal/m0_ckpt.pt"
            if not m0_path.exists() and t12_src is None and not any(src.glob("manifold_r*.npz")):
                # Scope rebuilt bases and encoder together; archived bases require their own M0.
                src = out / "t12_rebuilt"
                src.mkdir(exist_ok=True)
                m0_path = src / "m0_ckpt.pt"
                if not m0_path.exists():
                    print("Reconstructing the missing T12 M0 on days 0..5", flush=True)
                    ndt, head, info = gate.lgd.train_era_encoder(
                        "T12 workshop M0",
                        [r for d in range(6) for r in train[d]],
                        [r for d in range(6) for r in val[d]],
                        init,
                        tok,
                        idx,
                        device,
                        epochs=80,
                        batch_size=64,
                        lr=5e-4,
                        seed=42,
                        dataset_name=dataset,
                    )
                    tmp = m0_path.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(
                        {"encoder": ndt.encoder.state_dict(), "head": head.state_dict(), "info": info}, tmp
                    )
                    tmp.replace(m0_path)
                    del ndt, head
    ck = torch.load(m0_path, map_location="cpu", weights_only=False)
    model = gate.lgd.build_ctc_model(init, tok, device, seed=42, dataset_name=dataset)
    model[0].encoder.load_state_dict(ck["encoder"])
    model[1].load_state_dict(ck["head"])
    gate.ldt._freeze_model(*model)
    return SessionData(train, val, ordinals, model, tok, idx, device, src, past, m0_path)


def manifold(data, rank, out):
    """Prefer the gate's export. Fit missing ranks on the original past split."""
    path = data.src / f"manifold_r{rank}.npz"
    if not path.is_file():
        # Prevent a user-selected M0 from reusing a basis fitted to another checkpoint.
        digest = hashlib.sha256(data.model_path.read_bytes()).hexdigest()[:16]
        path = out / f"{data.src.name}_{digest}_r{rank}.npz"
    if path.exists():
        with np.load(path) as z:
            exp = {
                k: z[k]
                for k in (
                    "coords",
                    "B_rot",
                    "B_sh",
                    "B_sc",
                    "base_skew",
                    "base_shift",
                    "base_scale",
                    "skews",
                    "shifts",
                    "scales",
                )
            }
    else:
        rows = materialize([r for d in range(data.past) for r in data.train[d]])
        val = {d: materialize(data.val.get(d, [])) for d in range(data.past)}
        exp, _ = gate.slm.fit_shared_lie_manifold(
            f"workshop r={rank}",
            *data.model,
            rows,
            val,
            data.past,
            rows[0]["spikes"].shape[1],
            rank,
            *data.fit_args,
            batch_size=16,
        )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **exp)
        tmp.replace(path)
    if exp["coords"].shape != (data.past, rank):
        raise ValueError(f"Manifold {path} does not match the expected past split and rank")
    return exp, path


def causal_cohort(train, val, days):
    pools, audit = {}, {}
    for d in days:
        ev, tr = val.get(d, []), train.get(d, [])
        cutoff = min((int(r["block"]) for r in ev), default=None)
        pool = [r for r in tr if cutoff is not None and int(r["block"]) < cutoff]
        blocks = sorted({int(r["block"]) for r in pool})
        if pool:
            pools[d] = pool
        audit[d] = {
            "min_eval_block": cutoff,
            "eligible_blocks": blocks,
            "n_calibration": len(pool),
            "n_train": len(tr),
            "n_eval": len(ev),
            "n_eligible_eval": len(ev) if pool else 0,
            "reason": "eligible" if pool else ("no_earlier_block" if ev else "no_eval"),
        }
    return pools, audit


def score_day(data, d, rows, adapter, scorer, method, seed):
    _, preds = gate.eval_with_predictions(
        *data.model, {d: rows}, {d: adapter}, [d], *data.fit_args, scorer, **BEAM
    )
    for p, r in zip(preds, rows, strict=True):
        if (p["day"], p["block"], p["ref"]) != (d, int(r["block"]), r["sentence"]):
            raise ValueError("Decoder changed trial order")
        p.update(trial=int(r["trial"]), method=method, seed=seed)
    return preds


def clustered_comparison(runs_a, runs_b, n_boot=2000, seed=91):
    """Pair by physical day/block/trial, average seed errors, then resample corpus totals."""
    keys = None
    refs = None
    arrays = []
    for runs in (runs_a, runs_b):
        counts = []
        for run in runs:
            by_id = {(p["day"], p["block"], p["trial"]): p for p in run}
            if not by_id or len(by_id) != len(run):
                raise ValueError("Empty run or duplicate trial ID")
            if keys is None:
                keys = sorted(by_id)
                refs = [by_id[k]["ref"] for k in keys]
            if sorted(by_id) != keys or [by_id[k]["ref"] for k in keys] != refs:
                raise ValueError("Comparison requires the same trials and references in every run")
            vals = []
            for k in keys:
                p = by_id[k]
                vals.append(
                    [
                        subword_ctc.ctc_word_errors(p["ref"], p["lm"]),
                        subword_ctc.char_errors(p["ref"], p["greedy"]),
                    ]
                )
            counts.append(vals)
        arrays.append(np.mean(counts, axis=0))
    a, b = arrays
    days, day_idx = np.unique([k[0] for k in keys], return_inverse=True)
    report = {"n_trials": len(keys), "n_days": len(days), "n_boot": n_boot}
    for j, metric in enumerate(("lm_ctc_wer", "greedy_cer")):
        err_a, denom = a[:, j].T
        err_b = b[:, j, 0]
        totals = np.column_stack((err_a, err_b, denom))

        def rates(x):
            return 100 * x[..., :2] / np.maximum(1, x[..., 2:])

        point = rates(totals.sum(axis=0))
        result = {"a_pct": point[0], "b_pct": point[1], "diff_pp": point[0] - point[1]}
        for unit in ("trial", "day"):
            clusters = totals
            if unit == "day":
                clusters = np.zeros((len(days), 3))
                np.add.at(clusters, day_idx, totals)
            rng = np.random.default_rng(seed)
            sample = rng.integers(len(clusters), size=(n_boot, len(clusters)))
            boot = rates(clusters[sample].sum(axis=1))
            result[f"a_{unit}_ci95_pct"], result[f"b_{unit}_ci95_pct"] = np.percentile(
                boot, [2.5, 97.5], axis=0
            ).T.tolist()
            result[f"{unit}_ci95_pp"] = np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5]).tolist()
        report[metric] = result
    return report


class MatchedLie(gate.CleanLieAdapter):
    """Keep the gate parameterization but charge the full generator Frobenius L2."""

    def reg_loss(self):
        skew = self.res_skew_raw - self.res_skew_raw.T
        return super().reg_loss() + 0.25 * self.l2_res_sum * skew.square().sum()

    def effective_weight(self):
        with torch.autocast(self.skew0.device.type, enabled=False):
            sk, _, sc = self.current_params()
            return torch.matrix_exp(sk.float()) * sc.clamp(-2, 2).exp()


def w1_optimizers(so, affine):
    # Halve only skew LR. Double its decoupled decay to preserve lr * weight_decay.
    groups = [
        {"params": [so.res_skew_raw], "lr": 0.0005, "weight_decay": 0.2},
        {"params": [so.res_shift, so.res_scale], "lr": 0.001, "weight_decay": 0.1},
    ]
    if so.c is not None:
        groups.append({"params": [so.c], "lr": 0.08, "weight_decay": 0.0})
    return torch.optim.AdamW(groups), torch.optim.AdamW(affine.parameters(), lr=0.001, weight_decay=0.1)


@torch.no_grad()
def matched_step(so, affine, optimizers):
    """Take AdamW proposals. Scale the affine weight increment in its proposed direction
    to the realized SO linear-map displacement. The affine bias retains its own Adam step.
    """

    def affine_weight():
        return affine.A0 + affine.A0 @ affine.delta_w

    before_so, before_af = so.effective_weight(), affine_weight()
    before_dw = affine.delta_w.clone()
    for adapter, opt in zip((so, affine), optimizers, strict=True):
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
    target = float((so.effective_weight() - before_so).norm())
    proposal = float((affine_weight() - before_af).norm())
    if not (math.isfinite(target) and math.isfinite(proposal)):
        raise RuntimeError(f"Non-finite AdamW proposal: SO={target}, affine={proposal}")
    if proposal == 0 and target > 0:
        raise RuntimeError("Cannot match a positive SO move with a zero affine direction")
    factor = target / proposal if proposal else 1.0
    affine.delta_w.copy_(before_dw + factor * (affine.delta_w - before_dw))
    actual = float((affine_weight() - before_af).norm())
    if not math.isclose(actual, target, rel_tol=1e-4, abs_tol=1e-7):
        raise RuntimeError(f"Effective update mismatch: SO={target}, affine={actual}")
    sk = so.res_skew_raw - so.res_skew_raw.T
    return {
        "so_delta_W_fro": target,
        "affine_proposal_delta_W_fro": proposal,
        "affine_delta_W_fro": actual,
        "affine_step_multiplier": factor,
        "so_residual_fro": float(sk.norm()),
        "affine_residual_fro": float(affine.delta_w.norm()),
        "so_matrix_l2": float(0.5 * so.l2_res_sum * sk.square().sum()),
        "affine_matrix_l2": float(0.5 * affine.l2_res_sum * affine.delta_w.square().sum()),
        "so_total_penalty": float(so.reg_loss()),
        "affine_total_penalty": float(affine.reg_loss()),
    }


def fit_matched_pair(data, batch, so, affine, steps=25):
    opts = w1_optimizers(so, affine)
    encoder, head = data.model[0].encoder, data.model[1]
    smooth = encoder.smooth_and_noise
    logs = []
    try:
        for _ in range(steps):
            for adapter, opt in zip((so, affine), opts, strict=True):
                encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(smooth, adapter)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    data.device.type, dtype=torch.bfloat16, enabled=data.device.type == "cuda"
                ):
                    h, mask, *_ = encoder(
                        batch["spikes"],
                        batch["spikes_mask"],
                        batch["spikes_timestamp"],
                        batch["dataset_name"],
                        force_mask=False,
                    )
                    lp = head(h).float().log_softmax(dim=-1)
                lens, tgt = mask.sum(dim=1).long(), batch["target_lengths"]
                valid = (tgt > 0) & (tgt <= lens)
                if not valid.any():
                    raise ValueError("Five-shot batch has no valid CTC targets")
                loss = gate.lgd._ctc_loss_safe(lp[valid], batch["targets"][valid], lens[valid], tgt[valid])
                (loss + adapter.reg_loss()).backward()
            logs.append(matched_step(so, affine, opts))
    finally:
        encoder.smooth_and_noise = smooth
    return logs


def run_w1(data, pools, audit, out, lm):
    exp, basis_path = manifold(data, 8, out)
    basis = gate.ltb.normalize_exported_generators(exp)[:3]
    anchor = tuple(exp[k][-1] for k in ("skews", "shifts", "scales"))
    comparisons = {}
    for rank in (0, 8):
        pair = f"so_r{rank}_vs_rolling_affine"
        runs = [[], []]
        checks = []
        for seed in SEEDS:
            so_state = anchor
            af_state = gate.RollingAffineAdapter.init_from_so_state(*anchor)
            logs, preds_so, preds_af = [], [], []
            for d, info in audit.items():
                # Match the gate's rolling timeline: train-only sessions precede all later evaluations.
                pool = data.train[d] if info["reason"] == "no_eval" else pools.get(d, [])
                if not pool:
                    continue
                if len(pool) < 5:
                    raise ValueError(f"W1 requires five eligible support trials on day {d}")
                support = random.Random(seed + 3000 * d + 5).sample(pool, 5)
                batch = gate.s1.collate_ctc(materialize(support), *data.fit_args)
                so = MatchedLie(*so_state, *(b[:rank] for b in basis), l2_res_sum=LAMBDA).to(data.device)
                af = gate.RollingAffineAdapter(*af_state, l2_res_sum=LAMBDA).to(data.device)
                ids = " ".join(f"{r['block']}/{r['trial']}" for r in support)
                for step, row in enumerate(fit_matched_pair(data, batch, so, af), 1):
                    logs.append(dict(day=d, seed=seed, step=step, support_block_trial=ids, **row))
                so_state, af_state = so.export_numpy(), af.export_chained_numpy()
                if d in pools:
                    rows = materialize(data.val[d])
                    preds_so.extend(score_day(data, d, rows, so, lm, f"so_r{rank}", seed))
                    preds_af.extend(score_day(data, d, rows, af, lm, "rolling_affine", seed))
            save_csv(out / f"w1_{pair}_s{seed}_updates.csv", logs)
            save_csv(out / f"w1_{pair}_s{seed}_predictions.csv", preds_so + preds_af)
            checks.append(
                {
                    "seed": seed,
                    "n_steps": len(logs),
                    "max_abs_delta_W_fro_mismatch": max(
                        abs(r["so_delta_W_fro"] - r["affine_delta_W_fro"]) for r in logs
                    ),
                }
            )
            runs[0].append(preds_so)
            runs[1].append(preds_af)
        comparisons[pair] = clustered_comparison(*runs)
        comparisons[pair]["update_checks"] = checks
    save_json(
        out / "w1.json",
        dict(
            n_shots=5,
            steps=25,
            seeds=SEEDS,
            l2=LAMBDA,
            lm=LM,
            **BEAM,
            norm_target="SO effective linear map including channel scale; affine direction retained",
            m0=str(data.model_path),
            manifold=str(basis_path),
            cohort=audit,
            paired=comparisons,
        ),
    )


def tracking_initializers(data, out):
    rank = 8
    lie, lie_path = manifold(data, rank, out)
    rotations, lie_shifts, lie_scales, _ = gate.ltb.normalize_exported_generators(lie)
    lie_anchor = tuple(lie[k][-1] for k in ("skews", "shifts", "scales"))

    affine_path = data.src / f"affine_manifold_r{rank}.npz"
    if affine_path.is_file():
        with np.load(affine_path) as z:
            affine = {k: z[k] for k in ("A_basis", "B_sh", "B_sc", "coords", "Ws", "shifts", "scales")}
    else:
        past_train = materialize([r for d in range(data.past) for r in data.train[d]])
        past_val = materialize([r for d in range(data.past) for r in data.val.get(d, [])])
        affine, _ = gate.train_matched_affine_manifold(
            *data.model, past_train, past_val, data.past, lie_anchor[0].shape[0], rank, *data.fit_args
        )
    if affine["coords"].shape != (data.past, rank):
        raise ValueError("AffineTrack manifold must match the LieTrack past sessions and rank")
    scale = np.maximum(1e-3, np.std(affine["coords"], axis=0))
    affine_anchor = tuple(affine[k][-1] for k in ("Ws", "shifts", "scales"))
    lie_adapter = partial(gate.CleanLieAdapter, B_rot=rotations, B_sh=lie_shifts,
                          B_sc=lie_scales, l2_res_sum=LAMBDA)
    affine_adapter = partial(gate.CleanAffineSubspaceAdapter, A_basis=affine["A_basis"] * scale[:, None, None],
                             B_sh=affine["B_sh"] * scale[:, None], B_sc=affine["B_sc"] * scale[:, None],
                             l2_res_sum=LAMBDA)
    methods = {
        "lietrack_nofold": (lie_anchor, lie_adapter),
        "affinetrack_nofold": (affine_anchor, affine_adapter),
        "rolling_b2t_affine": (gate.RollingAffineAdapter.init_from_so_state(*lie_anchor),
                               partial(gate.RollingAffineAdapter, l2_res_sum=LAMBDA)),
    }
    return methods, {"lie_manifold": str(lie_path),
                     "affine_manifold": str(affine_path) if affine_path.is_file() else "fit on past sessions"}


def tracking_arm(data, pools, days, shots, methods, out, lm, label):
    steps = 40  # Hold the gate's 20-shot optimizer budget fixed across support sizes.
    runs = defaultdict(list)
    per_day, supports = [], []
    for seed in SEEDS:
        states = {name: anchor for name, (anchor, _) in methods.items()}
        predictions = defaultdict(list)
        for d in days:
            pool = pools[d]
            # Prefixes make the 5-shot support a subset of the 20-shot support.
            ranked = random.Random(seed + 3000 * d).sample(pool, len(pool))
            rows = materialize(ranked[:shots])
            supports.append(dict(day=d, seed=seed, block_trial=[[int(r["block"]), int(r["trial"])] for r in rows]))
            ev = materialize(data.val[d])
            for name, (_, build) in methods.items():
                adapter = gate.optimize_clean_adapter(
                    *data.model, rows, build(*states[name]), *data.fit_args,
                    steps=steps, lr_coord=0.08, lr_res=0.001, seed=seed,
                )
                states[name] = (adapter.export_chained_numpy() if name == "rolling_b2t_affine"
                                else adapter.export_numpy())
                preds = score_day(data, d, ev, adapter, lm, name, seed)
                predictions[name].extend(preds)
                word_errors, words = np.sum([subword_ctc.ctc_word_errors(p["ref"], p["lm"]) for p in preds], axis=0)
                char_errors, chars = np.sum([subword_ctc.char_errors(p["ref"], p["greedy"]) for p in preds], axis=0)
                per_day.append(dict(day=d, seed=seed, method=name, eligible_calibration=len(pool),
                                    n_support=len(rows), n_eval=len(ev),
                                    lm_ctc_wer_pct=100 * word_errors / max(1, words),
                                    greedy_cer_pct=100 * char_errors / max(1, chars)))
        if days:
            save_csv(out / f"w3_{label}_s{seed}_predictions.csv",
                     [p for preds in predictions.values() for p in preds])
        for name, preds in predictions.items():
            runs[name].append(preds)
    return dict(shots=shots, steps=steps, days=days, n_days=len(days),
                eligible_calibration_trials=sum(len(pools[d]) for d in days),
                eligible_eval_trials=sum(len(data.val[d]) for d in days), per_day=per_day, supports=supports,
                paired={f"{a}_vs_{b}": clustered_comparison(runs[a], runs[b]) for a, b in combinations(runs, 2)})


def run_w3(data, pools, audit, out, lm):
    runs = defaultdict(list)
    masks = gate.build_wire_preserving_masks(SEEDS)
    for name, mask in masks.items():
        if name == "same_wire_256x_so2":
            continue
        preds = []
        shuffled = name.startswith("wire_shuffled")
        seed = int(name.rsplit("_s", 1)[1]) if shuffled else None
        for d, pool in pools.items():
            ad = gate.optimize_clean_adapter(
                *data.model,
                materialize(pool),
                gate.CleanMaskedSOAdapter(mask),
                *data.fit_args,
                steps=100,
                lr_res=3e-3,
                seed=42,
            )
            preds.extend(score_day(data, d, materialize(data.val[d]), ad, lm, name, seed))
        save_csv(out / f"w3_{name}_predictions.csv", preds)
        runs["wire_shuffled_4x_so128" if shuffled else name].append(preds)
    comparisons = {f"{a}_vs_{b}": clustered_comparison(runs[a], runs[b]) for a, b in combinations(runs, 2)}
    methods, sources = tracking_initializers(data, out)
    arms = {}
    common_days = sorted(d for d in pools if len(pools[d]) >= 20)
    matched = {}
    for label, shots in (("k5", 5), ("k20", 20), ("full", None)):
        days = sorted(d for d in pools if len(pools[d]) >= (shots or 1))
        arms[label] = tracking_arm(data, pools, days, shots, methods, out, lm, label)
        # Restrict rolling history as well as evaluation to the common days.
        common_label = label if days == common_days else f"{label}_on_k20_days"
        if common_label != label:
            arms[common_label] = tracking_arm(data, pools, common_days, shots, methods, out, lm, common_label)
        matched[label] = common_label
    save_json(out / "w3.json", dict(cohort=audit, shuffle_seeds=SEEDS, paired=comparisons,
                                   tracking=arms, matched_20_shot_cohort=matched, tracking_sources=sources,
                                   m0=str(data.model_path), lm=LM, **BEAM))


def fit_day_and_halves(rows, fit_rotation, *, full_epochs=15, batch_size=32):
    """Three fresh fits with identical initialization and numbers of optimizer updates."""
    ordered = sorted(rows, key=lambda r: (int(r["block"]), int(r["trial"])))
    ids = [(int(r["block"]), int(r["trial"])) for r in ordered]
    if len(ordered) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Split-half requires at least two distinct chronological trials")
    mid = len(rows) // 2
    steps = full_epochs * math.ceil(len(rows) / batch_size)
    fit = partial(fit_rotation, batch_size=batch_size, target_steps=steps)
    full = fit(ordered)
    first = fit(ordered[:mid])
    second = fit(ordered[mid:])
    floor = gate.ldt.so_geodesic_dist(first, second) ** 2
    return full, {"adam_steps_per_fit": steps, "n_first": mid, "n_second": len(rows) - mid, "split_half_geo_msd": floor}


def binned_msd(lags, squared_distances, edges, weights=None):
    """Arithmetic mean lag and squared geodesic distance per nonempty [lo, hi) bin."""
    lag = np.asarray(lags)
    d2 = np.asarray(squared_distances)
    edges = np.asarray(edges)
    if lag.shape != d2.shape or np.any(d2 < 0) or not np.all(np.isfinite(d2)):
        raise ValueError("Expected a finite, nonnegative squared distance per pair")
    if np.any(np.diff(edges) <= 0) or np.any(lag < edges[0]) or np.any(lag >= edges[-1]):
        raise ValueError("Lag bin edges must increase and cover every observed lag")
    weights = np.ones_like(lag) if weights is None else weights
    idx = np.searchsorted(edges, lag, side="right") - 1

    def sums(w):
        return np.bincount(idx, weights=w, minlength=len(edges) - 1)

    counts, sum_dt, sum_d2 = sums(weights), sums(weights * lag), sums(weights * d2)
    return [
        {
            "lo": int(edges[k]),
            "hi": int(edges[k + 1]),
            "n_pairs": int(counts[k]),
            "mean_days": sum_dt[k] / counts[k],
            "mean_geo_msd": sum_d2[k] / counts[k],
        }
        for k in np.flatnonzero(counts)
    ]


def beta_geo(bins):
    if len(bins) < 2 or any(b["mean_geo_msd"] <= 0 for b in bins):
        return float("nan")
    # Equal weight for each occupied lag bin.
    x = np.log([b["mean_days"] for b in bins])
    y = np.log([b["mean_geo_msd"] for b in bins])
    centered = x - x.mean()
    return float(centered @ (y - y.mean()) / (centered @ centered))


def squared_geodesics(rotations):
    return np.array([gate.ldt.so_geodesic_dist(a, b) ** 2 for a, b in combinations(rotations, 2)])


def drift_statistics(dates, rotations, edges, **resampling):
    if len(dates) != len(rotations):
        raise ValueError("Expected one rotation per calendar date")
    return pair_statistics(dates, squared_geodesics(rotations), edges, **resampling)


def pair_statistics(dates, squared, edges, *, n_boot=2000, n_perm=1000, seed=42):
    """Moving-block bootstrap over endpoints and a one-sided shuffled-date test.

    Each bootstrap keeps the actual dates and distances of the sampled sessions.
    Endpoint multiplicities weight every original pair. Duplicate copies of the
    same session do not generate a positive-lag pair. Date permutations condition
    on the already fitted trajectory.
    """
    dates = np.asarray(dates)
    if len(dates) < 3 or np.any(np.diff(dates) <= 0):
        raise ValueError("Expected at least three strictly increasing calendar dates")
    n = len(dates)
    i, j = np.triu_indices(n, 1)
    lags = dates[j] - dates[i]
    bins = binned_msd(lags, squared, edges)
    beta = beta_geo(bins)
    if not np.isfinite(beta):
        raise ValueError("Need positive MSD in at least two occupied lag bins to estimate beta_geo")

    rng = np.random.default_rng(seed)
    block = max(1, round(n ** (1 / 3)))
    boot = []
    for _ in range(n_boot):
        starts = rng.integers(n, size=math.ceil(n / block))
        sample = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        freq = np.bincount(sample, minlength=n)
        slope = beta_geo(binned_msd(lags, squared, edges, freq[i] * freq[j]))
        if np.isfinite(slope):
            boot.append(slope)
    if len(boot) < 0.95 * n_boot:
        raise ValueError("Too few defined block-bootstrap slopes for a percentile interval")
    null = []
    for _ in range(n_perm):
        shuffled = rng.permutation(dates)
        slope = beta_geo(binned_msd(np.abs(shuffled[j] - shuffled[i]), squared, edges))
        if not np.isfinite(slope):
            raise ValueError("Undefined slope in the shuffled-date null")
        null.append(slope)
    # Finite randomization test including the observed assignment. The exhaustive
    # n! tail probability is not estimated as exceedances / n_perm.
    exceed = int(np.count_nonzero(np.asarray(null) >= beta))
    return {
        "bins": bins,
        "beta_geo": beta,
        "n_pairs": len(i),
        "n_days": n,
        "block_length_sessions": block,
        "bootstrap_replicates": n_boot,
        "valid_bootstrap_replicates": len(boot),
        "beta_geo_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "n_permutations": n_perm,
        "null_ge_observed": exceed,
        "p_greater": (exceed + 1) / (n_perm + 1),
        "permutation_method": "one-sided randomization rank (1 + exceedances) / (1 + permutations)",
        "null_beta_geo": null,
        "seed": seed,
    }


def fit_rotation(rows, *, data, base, basis, batch_size=32, target_steps=None):
    full_space = len(basis[0]) == 0
    ad = gate.CleanLieAdapter(*base, *basis, use_residual=full_space, l2_coord=1e-3, l2_res_sum=LAMBDA)
    sk, _, _ = gate.slm.fit_future_subspace_ceiling(
        *data.model, rows, ad, *data.fit_args, batch_size=batch_size, target_steps=target_steps,
        lr=0.001 if full_space else 0.08,
    )
    return gate.lgd.so_exp(sk)


def trajectory_statistics(dates, rotations, floors, past, edges, **resampling):
    # Computing a 512-channel geodesic is expensive. Slice endpoint pairs
    # before each bootstrap and permutation, and reuse their squared distances.
    i, j = np.triu_indices(len(dates), 1)
    squared = squared_geodesics(rotations)
    results = {}
    for name, start, end in (("all", 0, len(dates)), ("within_past", 0, past),
                             ("within_future", past, len(dates))):
        stats = pair_statistics(dates[start:end], squared[(i >= start) & (j < end)], edges, **resampling)
        floor = float(np.mean(floors[start:end]))
        stats["zero_lag_msd"] = floor
        for row in stats["bins"]:
            row["excess_geo_msd"] = row["mean_geo_msd"] - floor
        # Negative excess is informative. Preserve it and leave the log slope
        # undefined when any occupied bin is nonpositive.
        excess = beta_geo([dict(b, mean_geo_msd=b["excess_geo_msd"]) for b in stats["bins"]])
        stats["beta_geo_excess"] = excess if np.isfinite(excess) else None
        results[name] = stats
    return results


def run_w2(data, subject, out):
    span = int(np.ptp(data.ordinals))
    cuts = [1, 10, 20, 35, 55, 80] if subject == "t12" else [1, 15, 45, 100, 200, 360]
    edges = [cut for cut in cuts if cut <= span] + [span + 1]
    for rank in (0, 4, 8):
        if rank == 0:
            dim = materialize(data.train[0][:1])[0]["spikes"].shape[1]
            base = (np.zeros((dim, dim)), np.zeros(dim), np.zeros(dim))
            basis = tuple(np.empty((0, *param.shape)) for param in base)
            basis_path = None
        else:
            exp, basis_path = manifold(data, rank, out)
            basis = gate.ltb.normalize_exported_generators(exp)[:3]
            base = [exp[k] for k in ("base_skew", "base_shift", "base_scale")]

        fit = partial(fit_rotation, data=data, base=base, basis=basis)
        rotations, floors = [], []
        for d, ordinal in enumerate(data.ordinals):
            q, floor = fit_day_and_halves(materialize(data.train[d]), fit)
            rotations.append(q)
            floors.append(dict(day=d, date=dt.date.fromordinal(int(ordinal)).isoformat(), **floor))
        stats = trajectory_statistics(data.ordinals, rotations, [r["split_half_geo_msd"] for r in floors],
                                      data.past, edges)
        save_json(
            out / f"w2_{subject}_r{rank}.json",
            dict(
                description="diffusion-like scaling of fitted decoder rotations",
                dataset=subject,
                rank=rank,
                span_days=span,
                past_basis_sessions=data.past if rank else 0,
                m0=str(data.model_path),
                manifold=str(basis_path) if rank else None,
                fit="past-basis coordinates" if rank else "full SO(D) residual from identity",
                noise_floor="Mean squared split-half geodesic distance over sessions in each analysis.",
                sessions=floors,
                within_past=stats["within_past"],
                within_future=stats["within_future"],
                **stats["all"],
            ),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--parts", nargs="+", choices=("w1", "w2", "w3"), default=["w1", "w2", "w3"])
    parser.add_argument("--asset-root", type=Path, default=ROOT)
    parser.add_argument("--t12-m0", type=Path, help="T12 M0 used to fit the exported manifold")
    parser.add_argument("--t12-src", type=Path, help="Directory with the archived T12 manifold_r{4,8}.npz")
    parser.add_argument("--t15-m0", type=Path, help="T15 M0 used in the gate")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    root = args.asset_root.resolve()
    out = (args.out or root / "results/mechinterp/phase2/drift_workshop_controls").resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    # TF32 rounding can change a re-scaled affine GEMM by more than the norm audit tolerance.
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
    m0 = {s: p.resolve() if p else None for s, p in (("t12", args.t12_m0), ("t15", args.t15_m0))}
    t12_src = args.t12_src.resolve() if args.t12_src else None
    subjects = ["t12", "t15"] if "w2" in args.parts else ["t15"]
    for subject in subjects:
        data = load_sessions(subject, root, out, device, m0[subject], t12_src)
        if "w2" in args.parts:
            run_w2(data, subject, out)
        if subject == "t15" and set(args.parts) & {"w1", "w3"}:
            pools, audit = causal_cohort(data.train, data.val, range(data.past, len(data.ordinals)))
            n_eval = sum(a["n_eligible_eval"] for a in audit.values())
            excluded = [d for d, a in audit.items() if a["reason"] == "no_earlier_block"]
            save_json(
                out / "causal_cohort.json",
                {
                    "days": audit,
                    "eligible_days": len(pools),
                    "eligible_eval_trials": n_eval,
                    "no_earlier_block": excluded,
                },
            )
            print(
                f"T15 causal cohort: {len(pools)} days, {n_eval} trials; zero strictly earlier blocks: {excluded}",
                flush=True,
            )
            if not pools:
                raise ValueError("No eligible T15 evaluation days")
            scorer = ctc_lm_decoder.CausalLMScorer(LM, device=device, batch_size=48)
            if "w1" in args.parts:
                if (len(pools), n_eval) != (13, 229):
                    raise ValueError(
                        "W1 cohort differs from the gate benchmark (13 days, 229 trials); inspect audit"
                    )
                run_w1(data, pools, audit, out, scorer)
            if "w3" in args.parts:
                run_w3(data, pools, audit, out, scorer)
        del data


if __name__ == "__main__":
    main()

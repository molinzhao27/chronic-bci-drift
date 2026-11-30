#!/usr/bin/env python
"""T15 validation-only sequential calibration on the frozen workshop Stage-1 model."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import drift_workshop_controls as w
import numpy as np
import torch

from bit_experiments import unsupervised_lie_recal as u

METHODS = (
    "no_recal",
    "affine_corp",
    "affine_corp_conf",
    "so512_unsup",
    "so512_unsup_conf",
    "affine_frob_matched_corp",
    "ortho4x128_unsup",
    "ortho4x128_unsup_conf",
)
BUDGETS = (0, 5, 10, 20, 50)
PHASE = Path("results/mechinterp/phase2")


@dataclass(frozen=True)
class Settings:
    steps: int = 40
    lr: float = 0.001
    batch_size: int = 5
    decode_batch_size: int = 16
    pseudo_decoder: str = "ctc_greedy"
    gate: u.Gate = field(default_factory=u.Gate)
    seeds: tuple = w.SEEDS

    def __post_init__(self):
        if (
            min(self.steps, self.batch_size, self.decode_batch_size) < 1
            or not math.isfinite(self.lr)
            or self.lr <= 0
        ):
            raise ValueError("Step and batch sizes and learning rate must be positive")


def make_adapter(method, dim, device):
    if method.startswith("ortho4x128"):
        adapter = u.Rotation(dim, 4)
    elif method.startswith("so512"):
        adapter = u.Rotation(dim, 1)
    else:
        adapter = u.Affine(dim)
    return adapter.to(device)


def verify_cohort(audit, archive):
    days = {str(d): info for d, info in audit.items()}
    if (
        days != archive["days"]
        or sorted(audit) != list(range(30, 45))
        or sum(a["n_eligible_eval"] for a in audit.values()) != 229
    ):
        raise ValueError("T15 trial/block cohort differs from the archived W1–W3 audit")


def session_month(ordinal, first):
    """Calendar month offset from the first T15 session (August 2023 = 0)."""
    day, anchor = (dt.date.fromordinal(int(value)) for value in (ordinal, first))
    return 12 * (day.year - anchor.year) + day.month - anchor.month


def statistics(trajectory, methods, seeds, ordinals, months):
    # Physical trial identities and reference strings were checked at scoring time.
    lookup = {(r["day"], r["method"], r["seed"]): r for r in trajectory if r["n_eval"]}
    days = sorted({k[0] for k in lookup})
    counts, diagnostics = {}, {}
    for method in methods:
        counts[method], diagnostics[method] = {}, {}
        for metric in u.METRICS:
            daily = []
            for d in days:
                entries = [lookup[d, method, s]["metrics"][metric] for s in seeds]
                daily.append([np.mean([m["errors"] for m in entries]), entries[0]["denominator"]])
            counts[method][metric] = daily
            diagnostics[method][metric] = u.drift_diagnostics(days, daily, ordinals, months)
    pairs = list(combinations(METHODS, 2))
    for k in BUDGETS:
        rotation, affine = f"ortho4x128_k{k}", f"affine_k{k}"
        pairs.extend(
            [
                (rotation, affine),
                ("ortho4x128_unsup_conf", rotation),
                ("affine_corp", affine),
                ("affine_corp_conf", affine),
            ]
        )
    paired = {
        f"{a}_minus_{b}": {m: u.paired_days(counts[a][m], counts[b][m]) for m in u.METRICS} for a, b in pairs
    }
    for a, b in pairs:
        for metric in u.METRICS:
            ma, mb = diagnostics[a][metric], diagnostics[b][metric]
            for diagnostic in ("slope_pp_per_month", "late_minus_early_pp"):
                paired[f"{a}_minus_{b}"][metric][diagnostic + "_difference"] = (
                    ma[diagnostic] - mb[diagnostic]
                    if ma[diagnostic] is not None and mb[diagnostic] is not None
                    else None
                )
    return {
        "days": days,
        "paired": paired,
        "drift": diagnostics,
        "estimand": "corpus percentage-point difference after averaging seed errors within day",
        "inference": "two-sided exact within-day swaps and percentile bootstrap over paired physical days",
        "drift_periods": "early before elapsed calendar month 15, late from month 15",
    }


def run(data, stage, pools, audit, out, cfg, *, dim=512):
    if list(audit) != sorted(audit) or np.any(np.diff(data.ordinals) <= 0):
        raise ValueError("Session order must be strictly chronological")
    start = time.monotonic()
    arms = {name: None for name in METHODS}
    arms.update({f"{name}_k{k}": k for k in BUDGETS for name in ("ortho4x128", "affine")})
    states = {
        (name, seed): make_adapter(name, dim, stage.device)
        for name, k in arms.items()
        for seed in cfg.seeds
        if k != 0 and name != "no_recal"
    }
    frozen = u.Affine(dim).to(stage.device).requires_grad_(False)
    eye = torch.eye(dim, device=stage.device)
    months = {d: session_month(data.ordinals[d], data.ordinals[0]) for d in audit}
    trajectory, predictions = [], []
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "schema_version": 1,
        "settings": asdict(cfg),
        "split": "BIT-val",
        "status": "running",
        "m0": str(data.model_path),
        "init": "identity on M0 for every arm",
        "past_supervised_m0_days": {"start": 0, "end_inclusive": 9},
        "optimizer": "Adam, constant LR, weights carried forward, fresh moments each day",
        "matched_control": "match every realized SO(512) weight displacement; affine bias takes its Adam step",
        "ssl_pretraining": "BEST_core includes unlabeled spikes across all 45 sessions",
        "clinical_lm": w.LM,
        "beam": w.BEAM,
        "cohort": audit,
        "no_eval_policy": "W1: train-only session updates state, contributes no evaluation",
        "label_budget_policy": "nested draws without replacement, capped at available earlier trials",
        "month_origin": "calendar month of session 0 = 0",
    }
    w.save_json(out / "protocol.json", protocol)
    w.save_json(out / "trajectory.schema.json", u.trajectory_schema())
    for day, info in audit.items():
        train_only = info["reason"] == "no_eval"
        metadata = data.train[day] if train_only else pools.get(day, [])
        validation = data.val.get(day, []) if day in pools else []
        if validation and max(r["block"] for r in metadata) >= min(r["block"] for r in validation):
            raise ValueError("Calibration overlaps or follows the first validation block")
        for group in (metadata, validation):
            if any(r["day_idx"] != day for r in group) or len(
                {(r["block"], r["trial"]) for r in group}
            ) != len(group):
                raise ValueError("Wrong day or duplicate physical trial")
        pool = w.materialize(metadata)
        day_rows = []
        for seed in cfg.seeds:
            order = list(range(len(pool)))
            random.Random(seed + 3000 * day).shuffle(order)
            labeled = None
            so_steps = None
            for name, k in arms.items():
                adapter = states.get((name, seed), frozen)
                updates, matches, ids = 0, [], []
                support_texts = []
                with torch.no_grad():
                    start_dist = float((adapter.effective_weight() - eye).norm())
                if adapter is not frozen:
                    if k is None:
                        gate = cfg.gate if name.endswith("_conf") else u.Gate(mode="all")
                        support = u.pseudo_support(
                            stage, pool, adapter, cfg.pseudo_decoder, gate, cfg.decode_batch_size
                        )
                    else:
                        if labeled is None:
                            labeled = w.with_t15_sentences([pool[i] for i in order[: max(BUDGETS)]])
                        support = u.supervised_support(labeled[:k])
                    updates, moves, matches = u.update(
                        stage,
                        adapter,
                        support,
                        seed=seed + 3000 * day,
                        steps=cfg.steps,
                        lr=cfg.lr,
                        batch_size=cfg.batch_size,
                        measure_steps=name == "so512_unsup",
                        targets=so_steps if name == "affine_frob_matched_corp" else None,
                    )
                    if name == "so512_unsup":
                        so_steps = moves
                    ids = support.ids
                    support_texts = [row["sentence"] for row in support.rows]
                with torch.no_grad():
                    weight = adapter.effective_weight()
                    dist = float((weight - eye).norm())
                    defect = float((weight.T @ weight - eye).norm())
                    bias = float(adapter.bias.norm()) if isinstance(adapter, u.Affine) else 0.0
                mean_chars = (
                    float(np.mean([len(t) for t in support_texts])) if support_texts else 0.0
                )
                n_empty = sum(1 for t in support_texts if not t.strip())
                day_rows.append(
                    {
                        "day": day,
                        "date": dt.date.fromordinal(int(data.ordinals[day])).isoformat(),
                        "elapsed_month": months[day],
                        "method": name,
                        "seed": seed,
                        "n_available": len(pool),
                        "n_support": len(ids),
                        "mean_support_chars": mean_chars,
                        "n_empty_support": n_empty,
                        "support_block_trial": ids,
                        "label_budget": k,
                        "n_labels": len(ids) if k else 0,
                        "steps": updates,
                        "start_weight_from_identity_fro": start_dist,
                        "weight_from_identity_fro": dist,
                        "orthogonality_defect_fro": defect,
                        "bias_norm": bias,
                        "matched_steps": matches,
                        "n_eval": len(validation),
                        "metrics": None,
                    }
                )

        # Cross the evaluation boundary only after every adapter has finished today's updates.
        val = w.with_t15_sentences(w.materialize(validation))
        frozen_predictions = None
        for r in day_rows:
            if not val:
                continue
            adapter = states.get((r["method"], r["seed"]), frozen)
            if adapter is frozen and frozen_predictions is not None:
                rows = frozen_predictions
            else:
                greedy, clinical, _ = stage.decode(val, adapter, cfg.decode_batch_size, True)
                rows = [
                    {
                        "day": day,
                        "block": v["block"],
                        "trial": v["trial"],
                        "ref": v["sentence"],
                        "greedy": g,
                        "lm": l,
                    }
                    for v, g, l in zip(val, greedy, clinical, strict=True)
                ]
                if adapter is frozen:
                    frozen_predictions = rows
            r["metrics"] = u.error_counts(rows)
            predictions.extend(dict(p, method=r["method"], seed=r["seed"]) for p in rows)
        trajectory.extend(day_rows)
        print(
            f"Day {day} complete: {len(pool)} support, {len(val)} validation, "
            f"{(time.monotonic() - start) / 60:.1f} min elapsed",
            flush=True,
        )
        w.save_json(out / "trajectory.json", {"schema_version": 1, "days": trajectory})
        if predictions:
            w.save_csv(out / "predictions.csv", predictions)
    report = statistics(trajectory, arms, cfg.seeds, data.ordinals, months)
    report.update(
        schema_version=1,
        elapsed_seconds=time.monotonic() - start,
        peak_allocated_mib=(
            torch.cuda.max_memory_allocated(stage.device) / 2**20 if stage.device.type == "cuda" else None
        ),
    )
    w.save_json(out / "statistics.json", report)
    w.save_json(out / "protocol.json", dict(protocol, status="complete"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--asset-root", type=Path, default=w.ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--pseudo-decoder", choices=("ctc_greedy", "ctc_lm"), default="ctc_greedy")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--decode-batch-size", type=int, default=16)
    parser.add_argument("--gate", choices=("top", "soft"), default="top")
    parser.add_argument("--score", choices=("entropy", "max_prob"), default="entropy")
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args(argv)
    root = args.asset_root.resolve()
    out = (args.out or root / PHASE / "unsupervised_lie_recal").resolve()
    cfg = Settings(
        args.steps,
        args.lr,
        args.batch_size,
        args.decode_batch_size,
        args.pseudo_decoder,
        u.Gate(args.gate, args.score, args.fraction, args.temperature),
    )
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    data = w.load_sessions("t15", root, out, device, defer_labels=True)
    pools, audit = w.causal_cohort(data.train, data.val, range(data.past, len(data.ordinals)))
    verify_cohort(
        audit, json.loads((root / PHASE / "drift_workshop_controls/causal_cohort.json").read_text())
    )
    lm = w.ctc_lm_decoder.CausalLMScorer(w.LM, device=device, batch_size=16)
    stage = u.Stage1(data.model, *data.fit_args, w.gate.s1.collate_ctc, lm, w.BEAM)
    run(data, stage, pools, audit, out, cfg)


if __name__ == "__main__":
    main()

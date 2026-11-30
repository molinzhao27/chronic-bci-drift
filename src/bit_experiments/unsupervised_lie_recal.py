"""Sequential adapter-only CTC recalibration for a frozen Stage-1 decoder."""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bit_experiments import ctc_lm_decoder, day_adapter, subword_ctc


class Rotation(day_adapter.BlockDiagonalOrthogonalDayAdapter):
    """One carried rotation, in raw TX/SBP order, without learned shift or scale."""

    def __init__(self, dim, blocks):
        super().__init__(1, dim, num_blocks=blocks, wire_paired=blocks > 1)
        self.shift.requires_grad_(False)
        self.log_scale.requires_grad_(False)
        self.register_buffer("identity", torch.eye(self.block_dim))
        self.register_buffer("slot", torch.zeros(1, dtype=torch.long))

    def blocks(self):
        q = self.rotation_matrices(self.slot)[0]
        # One polar refinement removes matrix_exp scaling-and-squaring roundoff.
        # Apply it independently inside each anatomical block.
        return q - 0.5 * q @ (q.mT @ q - self.identity)

    def effective_weight(self):
        grouped = torch.block_diag(*self.blocks().unbind())
        return grouped[self.inv_perm][:, self.inv_perm]

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            blocks = self.blocks()
            if self.num_blocks == 1:
                return (x.float() @ blocks[0]).to(x.dtype)
            grouped = x.float()[..., self.perm].unflatten(-1, (self.num_blocks, self.block_dim))
            y = torch.einsum("...bi,bij->...bj", grouped, blocks).flatten(-2)
            return y[..., self.inv_perm].to(x.dtype)


class Affine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def effective_weight(self):
        return self.weight

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return (x.float() @ self.weight + self.bias).to(x.dtype)


@contextmanager
def adapted_encoder(encoder, adapter):
    smooth = encoder.smooth_and_noise
    try:
        encoder.smooth_and_noise = day_adapter.DayAdaptedPreSmooth(smooth, adapter)
        yield
    finally:
        encoder.smooth_and_noise = smooth


@dataclass(frozen=True)
class Gate:
    mode: str = "top"
    score: str = "entropy"
    fraction: float = 0.5
    temperature: float = 0.1

    def __post_init__(self):
        if self.mode not in ("all", "top", "soft") or self.score not in ("entropy", "max_prob"):
            raise ValueError("Unknown confidence gate")
        if not 0 <= self.fraction <= 1 or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid confidence fraction or temperature")

    def select(self, scores):
        """Higher scores are better, ties retain original trial order."""
        scores = np.asarray(scores, dtype=float)
        ids = np.flatnonzero(np.isfinite(scores))
        if self.mode == "top":
            keep = math.ceil(len(ids) * self.fraction)
            ids = np.sort(ids[np.argsort(-scores[ids], kind="stable")[:keep]])
        weights = np.ones(len(ids))
        if self.mode == "soft" and len(ids):
            weights = np.exp(np.maximum(-80.0, (scores[ids] - scores[ids].max()) / self.temperature))
            weights /= weights.mean()
        return ids, weights


class Stage1:
    def __init__(self, model, tok, dataset_idx, device, collate, lm, beam):
        ndt, self.head = model
        self.encoder = ndt.encoder
        for module in (ndt, self.head):
            module.requires_grad_(False).eval()
        self.tok, self.dataset_idx, self.device = tok, dataset_idx, device
        self.collate, self.lm, self.beam = collate, lm, beam

    def forward(self, rows):
        batch = self.collate(rows, self.tok, self.dataset_idx, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            hidden, mask, *_ = self.encoder(
                batch["spikes"],
                batch["spikes_mask"],
                batch["spikes_timestamp"],
                batch["dataset_name"],
                force_mask=False,
            )
            logits = self.head(hidden)
        return logits.float().log_softmax(-1), mask.sum(1).long(), batch

    @torch.no_grad()
    def decode(self, rows, adapter, batch_size, use_lm, score="entropy"):
        if use_lm and self.lm is None:
            raise ValueError("Clinical decoding requires the frozen language model")
        greedy, clinical, confidence = [], [], []
        with adapted_encoder(self.encoder, adapter):
            for start in range(0, len(rows), batch_size):
                # Allowlist the signal. The collator requires text even for inference.
                inputs = [{"spikes": r["spikes"], "sentence": ""} for r in rows[start : start + batch_size]]
                lp, lens, _ = self.forward(inputs)
                greedy.extend(subword_ctc.greedy_ctc_decode(lp, lens, self.tok))
                probs = lp.exp()
                frame_scores = (probs * lp).sum(-1) if score == "entropy" else probs.amax(-1)
                valid = torch.arange(lp.size(1), device=lp.device)[None, :] < lens[:, None]
                non_blank = valid & (lp.argmax(-1) != subword_ctc.BLANK_ID)
                nb_count = non_blank.sum(1)
                nb_mean = frame_scores.masked_fill(~non_blank, 0).sum(1) / nb_count.clamp_min(1)
                nb_mean = torch.where(nb_count > 0, nb_mean, torch.full_like(nb_mean, float("-inf")))
                confidence.extend(nb_mean.cpu().tolist())
                if use_lm:
                    arrays = [a[:n] for a, n in zip(lp.cpu().numpy(), lens.tolist(), strict=True)]
                    clinical.extend(
                        r.text
                        for r in ctc_lm_decoder.decode_log_probs_in_chunks(
                            arrays, self.tok, self.lm, chunk_size=batch_size, **self.beam
                        )
                    )
        return greedy, clinical, confidence


@dataclass
class Support:
    rows: list
    weights: np.ndarray
    ids: list


def pseudo_support(stage, rows, adapter, decoder, gate, batch_size):
    if decoder not in ("ctc_greedy", "ctc_lm"):
        raise ValueError(f"Unknown pseudo-label decoder {decoder}")
    greedy, clinical, scores = stage.decode(rows, adapter, batch_size, decoder == "ctc_lm", gate.score)
    texts = clinical if decoder == "ctc_lm" else greedy
    if gate.mode != "all":
        scores = [s if t.strip() else float("-inf") for s, t in zip(scores, texts, strict=True)]
    else:
        scores = [0.0 for _ in texts]
    ids, weights = gate.select(scores)
    return Support(
        [{"spikes": rows[i]["spikes"], "sentence": texts[i]} for i in ids],
        weights,
        [(rows[i]["block"], rows[i]["trial"]) for i in ids],
    )


def supervised_support(rows):
    return Support(
        [{"spikes": r["spikes"], "sentence": r["sentence"]} for r in rows],
        np.ones(len(rows)),
        [(r["block"], r["trial"]) for r in rows],
    )


@torch.no_grad()
def match_affine_step(adapter, before, target):
    """W1 control on the realized linear map. Keep the Adam bias proposal intact."""
    delta = adapter.weight - before
    proposal = float(delta.norm())
    if not math.isfinite(proposal) or (proposal == 0 and target > 0):
        raise RuntimeError(f"Cannot scale affine proposal of norm {proposal} to {target}")
    if proposal:
        adapter.weight.copy_(before + delta * (target / proposal))
    actual = float((adapter.weight - before).norm())
    if not math.isclose(actual, target, rel_tol=1e-4, abs_tol=1e-7):
        raise RuntimeError(f"Frobenius match failed: {actual} vs {target}")
    return {"so_delta_W_fro": target, "affine_proposal_delta_W_fro": proposal, "affine_delta_W_fro": actual}


def update(stage, adapter, support, *, seed, steps, lr, batch_size, measure_steps=False, targets=None):
    """One day's Adam steps. Only supplied support targets are visible to this function."""
    if not support.rows:
        if targets and any(targets):
            raise RuntimeError("Cannot match SO steps without affine support")
        return 0, [], []
    if targets is not None and len(targets) != steps:
        raise ValueError("Need one realized SO displacement per matched affine step")
    rng = random.Random(seed)
    params = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    movements, matches = [], []
    completed = 0
    eligible = list(range(len(support.rows)))
    with adapted_encoder(stage.encoder, adapter):
        while completed < steps and eligible:
            ids = rng.sample(eligible, min(batch_size, len(eligible)))
            opt.zero_grad(set_to_none=True)
            lp, lens, batch = stage.forward([support.rows[i] for i in ids])
            labels, lengths = batch["targets"], batch["target_lengths"]
            # Repeated adjacent labels require intervening blank frames. Empty
            # pseudo transcripts are valid all-blank CTC paths in the ungated arms.
            repeats = labels[:, 1:] == labels[:, :-1]
            positions = torch.arange(1, labels.size(1), device=lp.device)
            minimum = lengths + (repeats & (positions < lengths[:, None])).sum(1)
            valid = lens >= minimum
            losses = F.ctc_loss(
                lp.transpose(0, 1), labels, lens, lengths, reduction="none", zero_infinity=True
            )
            weights = torch.as_tensor(support.weights[ids], dtype=lp.dtype, device=lp.device) * valid
            if not valid.any():
                # Remove impossible transcripts and draw again without spending an Adam step.
                rejected = set(ids)
                eligible = [i for i in eligible if i not in rejected]
                continue
            loss = (weights * losses / lengths.clamp_min(1)).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
            with torch.no_grad():
                if measure_steps or targets is not None:
                    before = adapter.effective_weight().detach().clone()
                opt.step()
                if targets is not None:
                    matches.append(match_affine_step(adapter, before, targets[completed]))
                if measure_steps:
                    movements.append(float((adapter.effective_weight() - before).norm()))
            completed += 1
    if targets is not None and completed < len(targets):
        raise RuntimeError("Could not realize every paired SO step")
    return completed, movements, matches


METRICS = {
    "lm_ctc_wer": ("lm", subword_ctc.ctc_word_errors),
    "greedy_cer": ("greedy", subword_ctc.char_errors),
}


def error_counts(predictions):
    counts = {}
    for metric, (field, distance) in METRICS.items():
        pairs = [distance(p["ref"], p[field]) for p in predictions]
        errors, denominator = sum(v[0] for v in pairs), sum(v[1] for v in pairs)
        counts[metric] = {
            "errors": errors,
            "denominator": denominator,
            "pct": 100 * errors / max(1, denominator),
        }
    return counts


def paired_days(a, b, *, n_boot=10_000, seed=91):
    """Arrays are [physical day, (seed-averaged edits, reference units)]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(a[:, 1], b[:, 1]) or len(a) > 15:
        raise ValueError("Expected paired counts on the same at most 15 days")
    n = len(a)
    contrast, denom = a[:, 0] - b[:, 0], a[:, 1]
    # Swap the two entire methods within each physical day. Corpus denominator is fixed.
    masks = np.arange(2**n)[:, None] >> np.arange(n) & 1
    null = np.abs((1 - 2 * masks) @ contrast)
    p = float(np.mean(null >= abs(contrast.sum()) - 1e-10))
    draws = np.random.default_rng(seed).integers(n, size=(n_boot, n))
    boot = 100 * contrast[draws].sum(1) / denom[draws].sum(1).clip(1)
    return {
        "n_days": n,
        "n_boot": n_boot,
        "sign_patterns": 2**n,
        "p_two_sided": p,
        "diff_pp": float(100 * contrast.sum() / max(1, denom.sum())),
        "paired_day_ci95_pp": np.percentile(boot, [2.5, 97.5]).tolist(),
    }


def drift_diagnostics(days, counts, ordinals, months):
    """Pooled early/late errors and equal-day OLS slope per elapsed 30.44 days."""
    dates = np.array([ordinals[d] for d in days])
    late = np.array([months[d] >= 15 for d in days])
    counts = np.asarray(counts)
    rates = 100 * counts[:, 0] / counts[:, 1].clip(1)

    def period(mask):
        if not mask.any():
            return None
        errors, units = counts[mask].sum(axis=0)
        return float(100 * errors / max(1, units))

    def slope(mask):
        if mask.sum() < 2:
            return None
        x = (dates[mask] - dates[mask][0]) / 30.44
        return float(np.polyfit(x, rates[mask], 1)[0])

    all_days = np.ones(len(days), dtype=bool)
    early_rate, late_rate = period(~late), period(late)
    return {
        "early_days": np.array(days)[~late].tolist(),
        "late_days": np.array(days)[late].tolist(),
        "corpus_pct": period(all_days),
        "early_pct": early_rate,
        "late_pct": late_rate,
        "late_minus_early_pp": None if early_rate is None or late_rate is None else late_rate - early_rate,
        "slope_pp_per_month": slope(all_days),
        "early_slope_pp_per_month": slope(~late),
        "late_slope_pp_per_month": slope(late),
    }


def trajectory_schema():
    count = {"type": "integer", "minimum": 0}
    metric_counts = {
        "type": "object",
        "required": ["errors", "denominator", "pct"],
        "properties": {"errors": count, "denominator": count, "pct": {"type": "number"}},
    }
    metrics = {"type": "object", "required": list(METRICS), "properties": {k: metric_counts for k in METRICS}}
    properties = {
        "day": count,
        "seed": count,
        "date": {"type": "string", "format": "date"},
        "elapsed_month": count,
        "method": {"type": "string"},
        "n_available": count,
        "n_support": count,
        "mean_support_chars": {"type": "number", "minimum": 0},
        "n_empty_support": count,
        "n_eval": count,
        "steps": count,
        "n_labels": count,
        "label_budget": {"anyOf": [count, {"type": "null"}]},
        "support_block_trial": {
            "type": "array",
            "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": count},
        },
        "start_weight_from_identity_fro": {"type": "number", "minimum": 0},
        "weight_from_identity_fro": {"type": "number", "minimum": 0},
        "orthogonality_defect_fro": {"type": "number", "minimum": 0},
        "bias_norm": {"type": "number", "minimum": 0},
        "matched_steps": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["so_delta_W_fro", "affine_proposal_delta_W_fro", "affine_delta_W_fro"],
                "additionalProperties": {"type": "number", "minimum": 0},
            },
        },
        "metrics": {"anyOf": [metrics, {"type": "null"}]},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["schema_version", "days"],
        "properties": {
            "schema_version": {"const": 1},
            "days": {
                "type": "array",
                "items": {"type": "object", "required": list(properties), "properties": properties},
            },
        },
    }

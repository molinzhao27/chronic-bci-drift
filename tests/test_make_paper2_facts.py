"""Exercise the paper kit via its offline command line and evaluator file formats."""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bit_experiments import paper2_facts as p2
from bit_experiments.fettuccine_whisper import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "writeup/drift_workshop/kit"
RESULTS = ROOT / "results"


def generate(out, directories):
    args = [sys.executable, str(KIT / "make_drift_facts.py"), "--out-dir", str(out)]
    for run, directory in directories.items():
        args.extend(("--" + run.replace("_", "-") + "-recal", str(directory)))
    subprocess.run(args, check=True, cwd=out.parent, capture_output=True, text=True,
                   env=os.environ | {"DRIFT_RESULTS": str(RESULTS), "HF_HUB_OFFLINE": "1"})
    return json.loads((out / "facts_summary.json").read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_fixture(directory, subject):
    directory.mkdir()
    t15 = subject == "t15"
    channels = 512 if t15 else 256
    cohorts = ("all_future", "fettuccine5", "tail2025") if t15 else ("checkpoint",)
    method = "shift_scale_ortho4x128"
    shuffled = "ortho4x128_shuffled_unsup_carry_shuffled"
    methods = [method, shuffled, "ortho4x128_unsup_reset", "ortho4x128_shuffled"]
    pooled = [dict(cohort=c, method=m, k=k, seed=42, days=2, trials=4, wer=.375, cer=.125)
              for c in cohorts for k in ("0", "5", "10", "20", "50", "all") for m in methods
              if "unsup_" not in m or k == "0"]
    write_csv(directory / "pooled.csv", pooled)
    days = [34, 39] if t15 else [16, 17]
    sessions = [dict(method=m, k=k, seed=seed, day=day, calibration_minutes=minutes, wer=.375, cer=.125)
                for m, k in [(method, "5"), (shuffled, "0")]
                for day, seed, minutes in [(days[0], 42, 2), (days[0], 43, 4), (days[1], 42, 9)]]
    write_csv(directory / "per_session.csv", sessions)
    metrics = dict(pooled_delta=.0123456789, ci95=[-.03125, .067], mean_day_delta=.019, sign_flip_p=.5)
    contrasts = [dict(candidate=a, baseline=b, k="5", regime="supervised", cohort=cohorts[0],
                      day_scope="common_budgets", days=2, trials=4, seeds=2, day_ids=days, exact_sign_flip=True,
                      sign_flip_patterns=4, bootstrap_draws=10000, wer=metrics, cer=metrics)
                 for a, b in sorted(p2.CONTRASTS)]
    contrasts.append(dict(contrasts[0], candidate=method + "_shuffled_control", baseline=method,
                          k="0", regime="unsup_carry", day_scope="available"))
    (directory / "paired_comparisons.json").write_text(json.dumps(contrasts))
    past_lr = dict(days=[2, 3], selected={method: .003}, scores={method: [dict(lr=.003, wer=.25)]})
    (directory / "past_lr.json").write_text(json.dumps(past_lr))
    scores = {arm: dict(wer=n/16, cer=n/32, trials=3)
              for n, arm in enumerate(("zero_shot", "affine", "orthogonal", "symmetric", "block_so"), start=1)}
    rows = [dict(file=f"/vm/recal/affine/k5/s42/day{d}.pt", in_channels=channels, array_blocks=channels//128,
                 day=d, split="val", trial_ids=[0, 1, 2], scores=scores,
                 geometry=dict(delta_u_fro=1-index, det_u=(-1.)**index, chance_block_diagonal_fraction=128/channels,
                               delta_block_diagonal_energy_fraction=.4 if index == 0 else 1.))
            for index, d in enumerate(days)]
    (directory / "polar_wer.json").write_text(json.dumps(rows))


def test_committed_drift_and_offline_counts_with_pending_runs(tmp_path):
    directories = {k: tmp_path/k for k in p2.RUNS}
    out = tmp_path / "kit"
    summary = generate(out, directories)
    generated = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(generated) == {"facts_summary.json", "facts.md", "facts.tex"}
    generate(out, directories)
    assert generated == {p.name: p.read_bytes() for p in out.iterdir()}
    assert all(r["status"] == "pending" and "pooled" not in r and "polar" not in r
               for r in summary["recalibration"].values())
    for subject, rho in (("t15", .946287), ("t12", .520678)):
        raw = summary["raw_drift"][subject]
        original = p2.load_json(RESULTS / p2.RAW / f"raw_{subject}.json")
        for metric in p2.GEOMETRY:
            for scope, fit in raw["fits"][metric].items():
                assert original["fits"][metric][scope] == {k: v for k, v in fit.items() if k != "partial_spearman"}
        assert raw["fits"]["covariance_log_euclidean"]["all_pairs"]["partial_spearman"] == pytest.approx(rho, abs=1e-6)
    t15 = summary["raw_drift"]["t15"]
    assert t15["hiatus"]["days"] == 166
    assert t15["fits"]["pca_angle_l2_rad"]["excluding_hiatus"]["partial_spearman"] == pytest.approx(.874874, abs=1e-6)
    source_w2 = p2.load_json(RESULTS / p2.RAW / "w2_t15_hiatus.json")
    for row, original in zip(summary["w2_t15"]["ranks"], source_w2, strict=True):
        fit = row["excluding_hiatus"]
        assert fit["n_pairs"] == 756
        assert fit["ci_includes_zero"] == (row["rank"] == 0)
        assert [fit[k] for k in ("beta", "ci95", "permutation_p")] == [
            original["excluding_hiatus"][k] for k in ("beta", "ci95", "permutation_p")]
    for name, counts in summary["parameter_counts"].items():
        t15, small = name.startswith("t15"), name.endswith("small")
        n = 512 if t15 else 256
        trainable = counts["trainable"]
        assert set(trainable) == set(CONDITIONS)
        assert counts["array_shape"] == [n//128, 128]
        assert counts["whisper_backbone_total"] == (241734144 if small else 72593408)
        assert trainable["zero_shot"] == trainable["closed_form_shift_scale"] == 0
        assert trainable["lora_only"] == (589824 if small else 196608)
        assert trainable["prev_session_zero_shot"] == trainable["fettuccine_finetune"]
        assert trainable["fettuccine_finetune"] == {
            "t15_base": 6387136, "t12_base": 5993920, "t15_small": 6911680, "t12_small": 6518464}[name]
        assert trainable["so512"] == n*n
        assert trainable["ortho4x128_shuffled"] == trainable["ortho4x128"] == n*128
        assert trainable["shift_scale_ortho4x128"] == trainable["shift_scale_ortho4x128_shuffled"] == n*130
        assert trainable["ortho4x128_seq"] == n * 128
        assert trainable["shift_scale_ortho4x128_seq"] == n * 130
        assert counts["fraction_of_fettuccine_finetune"]["affine"] == (n*n+n)/trainable["fettuccine_finetune"]
    tex = generated["facts.tex"].decode()
    assert "raw.t15.pca_angle_l2_rad.excluding_hiatus.partial_spearman" in tex
    assert "w2.t15.rank0.excluding_hiatus.ci_includes_zero" in tex
    manuscript = list((KIT.parent / "sections").glob("*.tex")) + [KIT.parent / "main.tex"]
    for path in manuscript:
        for key in re.findall(r"\\fact\{([A-Za-z0-9]+)\}", path.read_text()):
            assert f"drift@{key}\\endcsname" in tex


def test_ingest_evaluator_formats_for_both_participants(tmp_path):
    directories = {k: tmp_path/k for k in p2.RUNS}
    for s in ("t15", "t12"):
        run_fixture(directories[f"{s}_base"], s)
    out = tmp_path / "kit"
    summary = generate(out, directories)
    for s, chance in (("t15", .25), ("t12", .5)):
        run = summary["recalibration"][f"{s}_base"]
        assert run["status"] == "available"
        pooled = run["pooled"]
        assert {r["k"] for r in pooled} == {"0", "5", "10", "20", "50", "all"}
        assert {r["cohort"] for r in pooled} == ({"all_future", "fettuccine5", "tail2025"} if s == "t15" else {"checkpoint"})
        assert all((r["wer"], r["cer"]) == (.375, .125) for r in pooled)
        assert {(r["arm"], r["regime"], r["shuffled_control"]) for r in pooled} == {
            ("shift_scale_ortho4x128", "supervised", False), ("ortho4x128", "unsup_reset", False),
            ("ortho4x128_shuffled", "supervised", False), ("ortho4x128_shuffled", "unsup_carry", True)}
        assert all(r["days"] == 2 and r["mean_daily_calibration_minutes"] == 6 for r in run["calibration_minutes"])
        assert len(run["key_contrasts"]) == 10
        for c in run["key_contrasts"]:
            assert c["exact_sign_flip"] and c["sign_flip_patterns"] == 4
            for metric in ("wer", "cer"):
                assert c[metric]["sign_flip_p"] == .5
                if c["regime"] == "unsup_carry":
                    assert c["candidate"] == "shift_scale_ortho4x128"
                    assert c[metric]["ci95"] == [-.067, .03125]
                    assert c[metric]["pooled_delta"] == -.0123456789
                else:
                    assert c[metric]["ci95"] == [-.03125, .067]
                    assert c[metric]["pooled_delta"] == .0123456789
        assert run["past_lr"]["selected"] == {"shift_scale_ortho4x128": .003}
        group, = run["polar"]["groups"]
        assert (group["method"], group["k"], group["seed"]) == ("affine", "5", 42)
        assert group["mean_delta_block_diagonal_energy_fraction"] == .4
        assert group["defined_energy_fractions"] == 1
        assert group["chance_block_diagonal_fraction"] == chance
        assert group["det_u_counts"] == {"1.0": 1, "-1.0": 1}
        assert group["mean_per_matrix_scores"]["polar_u"]["wer"] == 3/16
        assert group["mean_per_matrix_scores"]["polar_p"]["cer"] == 4/32
    tex = (out / "facts.tex").read_text()
    assert "polar.t12_base.affine.k5.s42.polar_u.wer" in tex
    assert "paired.t15_base.all_future.available.unsup_carry.k0.shift_scale_ortho4x128.vs." in tex
    assert "0.0123456789" in tex
    assert "50.00%" in (out / "facts.md").read_text()
    (directories["t12_base"] / "polar_wer.json").unlink()
    partial = p2.ingest_run(directories["t12_base"], "t12")
    assert partial["status"] == "partial" and partial["files"]["polar_wer.json"] == "pending"
    assert "polar" not in partial and partial["pooled"]


def test_wrong_participant_polar_rejected(tmp_path):
    directory = tmp_path / "t15"
    run_fixture(directory, "t15")
    with pytest.raises(ValueError, match="participant"):
        p2.ingest_run(directory, "t12")

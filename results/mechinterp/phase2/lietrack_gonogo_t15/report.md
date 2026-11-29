# LieTrack Decisive Go/No-Go Gate Report (T15 20-Month Benchmark)

> **Provenance:** BEST_core SSL encoder saw unlabeled spikes from all 45 sessions; supervised M0 saw d0..9 labels; manifolds saw d0..29 labels; d30..44 are strictly label-unseen.
> **LM:** `Qwen/Qwen2.5-0.5B` (`alpha=0.6`, `beta=0.8` tuned on split-half A of past `d0..29` val; held-half B CTC-WER `32.67%`, raw WER `37.37%`).
> **M0 (`d0..9` val):** Greedy `13.39%` CER / `29.28%` CTC-WER → **Clinical LM-Beam `21.65%` CTC-WER** (`30.66%` raw WER, `11.06%` CER).
> **Hold `d29` (`d30..44`):** Lie anchor `85.34%` LM CTC-WER (`60.28%` CER) | Affine anchor `84.42%` LM CTC-WER (`60.55%` CER).

## 1. Pure Subspace Ceiling (Full Day Train, `r=8`, ZERO Residual)

| Subspace (`r=8`) | All Greedy CER | **All LM CTC-WER** | Near LM CTC-WER | Far LM CTC-WER |
|---|---:|---:|---:|---:|
| `fixed_lie_r8` | 57.65% | **82.37%** | 73.80% | 97.14% |
| `fixed_affine_r8` | 58.90% | **82.87%** | 73.31% | 99.33% |
| `random_lie_r8` | 61.05% | **85.41%** | 77.71% | 98.65% |

- Paired Bootstrap `fixed_lie_r8 - fixed_affine_r8`: `-0.49 pp` (95% CI `[-2.24, 1.15]`, sig=`False`)

## 2. Multi-Seed Rolling Gate (`N = 5`, 3 seeds, shared `l2_res_sum=0.05`, `lr_res=0.001`, strict causal pools)

| Method | All Greedy CER | **All LM CTC-WER** | Near / Far LM CTC-WER | `||c·B||_F` | `||res||_F` |
|---|---:|---:|---:|---:|---:|
| `fixed_lie_r8` | 59.58% | **84.19%** | 75.9% / 98.4% | 10.08 | 0.00 |
| `fixed_affine_r8` | 60.09% | **83.76%** | 75.2% / 98.4% | 12.30 | 0.00 |
| `lietrack_nofold` | 49.32% | **72.58%** | 64.2% / 87.1% | 2.17 | 3.30 |
| `lietrack_pinned_fold` | 49.29% | **72.46%** | 64.1% / 86.8% | 2.66 | 3.26 |
| `affinetrack_nofold` | 52.30% | **75.72%** | 67.1% / 90.6% | 3.13 | 3.12 |
| `residual_only_so512` | 50.06% | **73.63%** | 65.3% / 87.9% | 0.00 | 3.40 |
| `random_basis_plus_res` | 50.84% | **74.32%** | 65.7% / 89.2% | 1.40 | 3.40 |
| `rolling_b2t_affine` | 57.44% | **79.74%** | 70.0% / 96.5% | 0.00 | 2.55 |

**Key Paired 95% Bootstrap CIs (negative = first method better):**
- `fixed_lie_vs_fixed_affine_lm_wer`: `+0.43 pp` (95% CI `[-0.56, 1.36]`, sig=`False`)
- `fixed_lie_vs_fixed_affine_cer`: `-0.51 pp` (95% CI `[-1.16, 0.15]`, sig=`False`)
- `lt_nofold_vs_affinetrack_lm_wer`: `-3.13 pp` (95% CI `[-4.43, -1.85]`, sig=`True`)
- `lt_nofold_vs_res_only_so_lm_wer`: `-1.05 pp` (95% CI `[-2.12, 0.0]`, sig=`False`)
- `lt_nofold_vs_res_only_so_cer`: `-0.74 pp` (95% CI `[-1.34, -0.16]`, sig=`True`)
- `lt_nofold_vs_rnd_plus_res_lm_wer`: `-1.73 pp` (95% CI `[-2.81, -0.7]`, sig=`True`)
- `lt_nofold_vs_rolling_b2t_lm_wer`: `-7.15 pp` (95% CI `[-8.32, -5.91]`, sig=`True`)
- `lt_fold_vs_lt_nofold_lm_wer`: `-0.12 pp` (95% CI `[-1.07, 0.86]`, sig=`False`)
- `lt_nofold_vs_hold_lm_wer`: `-12.76 pp` (95% CI `[-14.18, -11.3]`, sig=`True`)

## 2. Multi-Seed Rolling Gate (`N = 20`, 3 seeds, shared `l2_res_sum=0.05`, `lr_res=0.001`, strict causal pools)

| Method | All Greedy CER | **All LM CTC-WER** | Near / Far LM CTC-WER | `||c·B||_F` | `||res||_F` |
|---|---:|---:|---:|---:|---:|
| `fixed_lie_r8` | 58.75% | **82.66%** | 74.6% / 96.6% | 9.45 | 0.00 |
| `fixed_affine_r8` | 59.85% | **83.59%** | 74.6% / 99.1% | 13.02 | 0.00 |
| `lietrack_nofold` | 44.34% | **66.77%** | 59.2% / 79.8% | 1.46 | 2.61 |
| `lietrack_pinned_fold` | 44.22% | **66.73%** | 58.7% / 80.6% | 1.80 | 2.62 |
| `affinetrack_nofold` | 44.50% | **67.63%** | 59.6% / 81.5% | 2.25 | 2.57 |
| `residual_only_so512` | 45.30% | **67.61%** | 59.0% / 82.4% | 0.00 | 2.72 |
| `random_basis_plus_res` | 45.50% | **68.13%** | 59.4% / 83.2% | 0.92 | 2.72 |
| `rolling_b2t_affine` | 43.75% | **65.37%** | 57.2% / 79.4% | 0.00 | 2.27 |

**Key Paired 95% Bootstrap CIs (negative = first method better):**
- `fixed_lie_vs_fixed_affine_lm_wer`: `-0.93 pp` (95% CI `[-2.01, 0.08]`, sig=`False`)
- `fixed_lie_vs_fixed_affine_cer`: `-1.09 pp` (95% CI `[-1.73, -0.48]`, sig=`True`)
- `lt_nofold_vs_affinetrack_lm_wer`: `-0.87 pp` (95% CI `[-2.17, 0.52]`, sig=`False`)
- `lt_nofold_vs_res_only_so_lm_wer`: `-0.85 pp` (95% CI `[-1.91, 0.3]`, sig=`False`)
- `lt_nofold_vs_res_only_so_cer`: `-0.97 pp` (95% CI `[-1.6, -0.37]`, sig=`True`)
- `lt_nofold_vs_rnd_plus_res_lm_wer`: `-1.36 pp` (95% CI `[-2.37, -0.29]`, sig=`True`)
- `lt_nofold_vs_rolling_b2t_lm_wer`: `+1.40 pp` (95% CI `[0.19, 2.63]`, sig=`True`)
- `lt_fold_vs_lt_nofold_lm_wer`: `-0.04 pp` (95% CI `[-0.95, 0.82]`, sig=`False`)
- `lt_nofold_vs_hold_lm_wer`: `-18.57 pp` (95% CI `[-20.19, -16.83]`, sig=`True`)

## 3. Wire-Preserving Causal Array-Boundary Control (`d30..44`, from identity)

| Mask | Rot Params | All Greedy CER | **All LM CTC-WER** | Near / Far LM CTC-WER |
|---|---:|---:|---:|---:|
| `full_so512` | 130,816 | 35.11% | **54.67%** | 48.3% / 65.7% |
| `anatomical_4x_so128` | 32,512 | 38.68% | **57.88%** | 49.3% / 72.7% |
| `same_wire_256x_so2` | 256 | 69.73% | **95.86%** | 94.4% / 98.3% |
| `shift_scale_only` | 0 | 71.60% | **96.78%** | 95.6% / 98.8% |
| `wire_shuffled_4x_so128_s42` | 32,512 | 39.87% | **59.37%** | 51.7% / 72.6% |
| `wire_shuffled_4x_so128_s43` | 32,512 | 39.79% | **59.99%** | 51.9% / 73.9% |
| `wire_shuffled_4x_so128_s44` | 32,512 | 40.98% | **60.24%** | 51.9% / 74.6% |

- Paired Bootstrap `anatomical_4x_so128 - wire_shuffled_4x_so128`: LM CTC-WER `-1.98 pp` (95% CI `[-3.23, -0.76]`, sig=`True`) | Greedy CER `-1.54 pp` (95% CI `[-2.14, -0.88]`, sig=`True`)

- Elapsed: `62.28 min`

## 4. Post-Audit Non-Pseudo-Replicated CIs & Caveats (Astra + Fable Review)

Recomputed directly from the saved per-trial predictions on `pc` (clustering over the `229` unique trials averaged across 3 seeds and over the `13` unique evaluated days, eliminating 3× seed pseudo-replication):

| Comparison | Point Δ | Trial-Clustered (229) 95% CI | Day-Clustered (13) 95% CI |
|---|---:|---|---|
| `N=5` `lietrack_nofold` vs `rolling_b2t_affine` (WER) | `-7.15 pp` | `[-8.47, -5.83]` (sig) | `[-9.70, -4.94]` (sig) |
| `N=5` `residual_only_so512` vs `rolling_b2t_affine` (WER) | `-6.10 pp` | `[-7.38, -4.73]` (sig) | `[-8.27, -3.96]` (sig) |
| `N=5` `lietrack_nofold` vs `affinetrack_nofold` (WER) | `-3.13 pp` | `[-4.61, -1.75]` (sig) | `[-5.42, -1.12]` (sig) |
| `N=5` `lietrack_nofold` vs `random_basis_plus_res` (WER) | `-1.73 pp` | `[-2.81, -0.64]` (sig) | `[-2.81, -0.73]` (sig) |
| `N=5` `lietrack_nofold` vs `residual_only_so512` (CER) | `-0.74 pp` | `[-1.40, -0.07]` (sig) | `[-1.49, -0.14]` (sig) |
| `N=5` `lietrack_nofold` vs `residual_only_so512` (WER) | `-1.05 pp` | `[-2.19, +0.14]` (ns) | `[-2.00, -0.38]` (sig) |
| `N=5` `lietrack_pinned_fold` vs `lietrack_nofold` (WER) | `-0.12 pp` | `[-1.06, +0.78]` (ns) | `[-1.19, +0.94]` (ns) |
| `N=20` `lietrack_nofold` vs `rolling_b2t_affine` (WER) | `+1.40 pp` | `[+0.21, +2.54]` (sig) | `[+0.30, +2.54]` (sig) |
| `anatomical_4x_so128` vs `wire_shuffled_4x_so128` (WER) | `-1.98 pp` | `[-3.83, -0.12]` (sig) | `[-4.39, -0.07]` (sig) |
| `anatomical_4x_so128` vs `wire_shuffled_4x_so128` (CER) | `-1.54 pp` | `[-2.47, -0.63]` (sig) | `[-2.70, -0.34]` (sig) |

**Recorded Technical Caveats & Strategic Verdict:**
1. Under Adam, `raw - raw^T` moves at `2x lr_res` and pays `0.5x` Frobenius L2 vs unconstrained `delta_w` (`1x lr_res`), partially contributing to `SO(512)`'s speed advantage at `N=5` (25 steps).
2. Online basis folding is retired (`-0.12 pp`, ns), and pure fixed `r=8` Lie ties fixed `r=8` affine (`+0.43 pp`, ns).
3. Step 3 (ceiling) and Step 5 (wire-preserving array control) used full `train_by_day` (days 31, 41, 43 include blocks after val); Step 4 (`N=5`, `N=20`) used strictly earlier causal blocks on all 13 evaluated days.
4. **Decision (Astra + Fable):** Close standalone Chrono-Lie development (bank five-shot `SO(D)` + `4xSO(128)` array-grouping as an analysis/workshop note) and pivot compute to zero-retraining **P1 Diffusion Prior-Swap / Internal LM Subtraction**.

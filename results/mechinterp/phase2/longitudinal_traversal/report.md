# Longitudinal Neural Drift Manifold Traversal on SO(256) (T12, 24 Days / 119 Days)

- **Dataset:** T12 (`willett_2023_text`, 24 sessions `2022-04-28` → `2022-08-25`, 119 days; `BIT-test` locked)
- **Causal Split:** Base encoder `M0` trained on days `0..5` | Past drift-subspace basis learned ONLY on days `0..15` | Unseen future test days `16..23` (142 val trials)
- **Unadapted M0 vs Oracle:** All-24 CER `57.75%` → `39.51%` | Future (`d16..23`) CER `70.63%` → hold `d15` `50.52%` → oracle `39.75%`

## 1. Physics of Chronic Implant Drift on SO(256)

- **Diffusion scaling exponent** ($\mathrm{MSD} \propto \Delta t^\beta$, 276 day pairs): `SO(256)` geodesic **$\beta = 0.04$**, shift $\beta = 0.21$, log-scale $\beta = 0.23$ ($\beta \approx 1$ = Brownian diffusion, $\beta \approx 2$ = ballistic drift).
- **Step-to-step Lie tangent autocorrelation:** lag-1 mean `-0.090` (±0.033), lag-2 mean `-0.001`.

| Calendar Lag Bin | Pairs | Mean Lag | Mean Geodesic Dist | Mean Geodesic MSD |
|---|---:|---:|---:|---:|
| 1-10d | 35 | 5.9d | 25.46 | 649.3 |
| 10-20d | 36 | 14.7d | 25.96 | 674.7 |
| 20-35d | 53 | 26.2d | 26.19 | 686.6 |
| 35-55d | 58 | 43.4d | 26.63 | 709.5 |
| 55-80d | 58 | 65.8d | 26.89 | 722.9 |
| 80-125d | 36 | 94.6d | 27.08 | 733.5 |

## 2. Intrinsic Dimensionality & Out-of-Sample Future Subspace Projection

Past-learned `so(256)` PCA basis (days `0..15` only) evaluated strictly out-of-sample on unseen future days `16..23` (ambient dimension = `32,640`; isotropic random $k=8$ chance = `0.025%`):

| Subspace dim $k$ | Past `so(256)` Var | Future OOS `so(256)` $R^2$ | Future OOS Shift $R^2$ | Future OOS Scale $R^2$ | Subspace Ceiling CER (Future) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.5% | **0.1%** | 6.7% | 20.6% | — |
| 2 | 16.3% | **0.1%** | 14.5% | 22.3% | 61.43% |
| 4 | 31.5% | **0.2%** | 15.1% | 25.6% | 62.39% |
| 6 | 45.7% | **0.2%** | 16.0% | 26.0% | — |
| 8 | 59.7% | **0.2%** | 17.2% | 27.5% | 60.37% |
| 12 | 85.6% | **0.2%** | 19.0% | 29.1% | 61.08% |
| 15 | 100.0% | **0.3%** | 20.4% | 29.9% | 61.43% |

## 3. Dense Anchor-Sparse Geodesic Interpolation Across All 24 Days

| Anchor Budget | Held-out Days | Raw M0 CER | Hold Past Anchor CER | Piecewise Geodesic CER | Oracle CER |
|---|---:|---:|---:|---:|---:|
| 2_anchors (d0,d23) | 22 | 57.74% | 68.51% | **57.45%** | 39.31% |
| 3_anchors (d0,d11,d23) | 21 | 57.35% | 61.45% | **51.08%** | 39.13% |
| 5_anchors (every ~6d) | 19 | 57.86% | 53.54% | **46.63%** | 39.38% |
| 8_anchors (every ~3d) | 16 | 57.41% | 48.32% | **43.03%** | 38.60% |

## 4a. Few-Shot Supervised Traversal on Unseen Future Days (`d16..23`, start = `Q_15`)

Baselines on future `d16..23`: Raw `M0` = `70.63%` | Hold `Q_15` (`N=0`) = `50.52%` | Oracle = `39.75%`.

| Shots $N$/day | Joint $k=4$ (4p) | Joint $k=8$ (8p) | Joint $k=12$ (12p) | Decoupled $k=8$ (24p) | Decoupled $k=15$ (45p) | Random $k=8$ (null) | Full SO(256) (33k p) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54.27% | 56.42% | 59.06% | **59.94%** | **65.11%** | 61.68% | 70.36% |
| 3 | 52.41% | 54.93% | 53.16% | **55.96%** | **59.77%** | 57.42% | 69.02% |
| 5 | 51.98% | 54.05% | 54.42% | **56.34%** | **56.94%** | 58.18% | 67.48% |
| 10 | 50.32% | 51.75% | 52.43% | **51.75%** | **53.16%** | 55.43% | 62.16% |
| 20 | 50.74% | 52.00% | 50.01% | **50.79%** | **51.60%** | 53.77% | 58.28% |

## 4b. Zero-Label (Unsupervised) Test-Time Traversal on Unseen Future Days (`d16..23`)

| Method | Future Val CER | Future Val WER | Delta vs Hold `Q_15` |
|---|---:|---:|---:|
| hold_last_past (`Q_15`, 0 steps) | 50.52% | 86.50% | +0.00 pp |
| pseudo_ctc · subspace_joint_k8 | 50.04% | 86.86% | -0.48 pp |
| tent_ent · subspace_joint_k8 | 53.19% | 87.59% | +2.67 pp |
| pseudo_ctc · subspace_decoupled_k8 | 50.69% | 85.28% | +0.18 pp |
| tent_ent · subspace_decoupled_k8 | 52.66% | 87.83% | +2.14 pp |
| pseudo_ctc · subspace_decoupled_k15 | 51.22% | 85.16% | +0.71 pp |
| tent_ent · subspace_decoupled_k15 | 56.69% | 90.15% | +6.18 pp |
| pseudo_ctc · random_subspace_k8 | 50.44% | 86.37% | -0.08 pp |
| tent_ent · random_subspace_k8 | 53.09% | 86.62% | +2.57 pp |
| pseudo_ctc · full_so256 | 51.20% | 85.40% | +0.68 pp |
| tent_ent · full_so256 | 61.76% | 91.48% | +11.24 pp |
| oracle_full_day (all ~350 labeled trials) | 39.75% | 75.30% | -10.76 pp |

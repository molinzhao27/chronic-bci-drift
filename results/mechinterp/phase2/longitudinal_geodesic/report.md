# Longitudinal Geodesic Drift on SO(D): 3-Era Interpolation & Extrapolation (T12)

T12 (`willett_2023_text`, 24 sessions across 119 days, `2022-04-28` -> `2022-08-25`; BIT-test locked):
- **Era 1:** days 0–7 (`2022-04-28`..`2022-06-07`, 2720 tr / 127 va)
- **Era 2:** days 8–15 (`2022-06-14`..`2022-07-21`, 2960 tr / 171 va; +40.0d)
- **Era 3:** days 16–23 (`2022-07-27`..`2022-08-25`, 3120 tr / 142 va; +42.8d)
- Calendar ratios: `alpha_interp = 0.483`, `beta_extrap = 1.069`

## Part A — Electrode-Space SO(256) Drift on Frozen Era-1 Encoder (`M1`)

**Unadapted M1 drift:** Era 1 CER `32.70%` (WER `67.39%`) -> Era 2 CER `52.15%` (`83.24%`) -> Era 3 CER `64.63%` (`93.55%`).

**Lie-algebra geometry (`so(256)`):** `||log Q12||_F = 14.88`, `||log Q23||_F = 21.62`, `||log Q13||_F = 21.82` | `cos(log Q12, log Q23) = -0.174` | `cos(log Q12, log Q13) = +0.203` | `shift cos(12,23) = -0.058` | `scale cos(12,23) = +0.239`.

### A1. Geodesic Interpolation on Era 2 val (`Q_{1->3}^alpha`, zero-shot)

| Method | Era 2 Val CER | Era 2 Val WER |
|---|---:|---:|
| raw_era1 (a=0.00) | 52.15% | 83.24% |
| interp_full (a=0.25) | 46.49% | 78.23% |
| interp_full (a=0.50) | 42.75% | 73.77% |
| interp_full (a_cal=0.48) | 42.82% | 74.23% |
| interp_full (a=0.75) | 44.27% | 76.50% |
| full_1to3 (a=1.00) | 52.06% | 85.15% |
| interp_rot_only (a=0.50) | 43.78% | 75.68% |
| interp_shift_scale_only (a=0.50) | 50.88% | 82.15% |
| random_ortho_same_angle (a=0.50) | 57.29% | 87.43% |
| oracle_1to2 | 36.47% | 67.67% |

### A2. Geodesic Extrapolation on Unseen Future Era 3 val (`Q_{1->2}^gamma`, zero-shot)

| Method | Era 3 Val CER | Era 3 Val WER |
|---|---:|---:|
| raw_era1 (g=0.00) | 64.63% | 93.55% |
| hold_era2 (g=1.00) | 45.60% | 80.54% |
| extrap_full (g=1.25) | 49.41% | 85.40% |
| extrap_full (g=1.50) | 60.07% | 94.16% |
| extrap_full (g_cal=2.07) | 74.99% | 107.06% |
| extrap_full (g=2.00) | 74.49% | 106.93% |
| extrap_rot_only (g=1.50) | 60.50% | 94.65% |
| extrap_rot_only (g=2.00) | 75.40% | 106.20% |
| extrap_shift_scale_only (g=2.00) | 46.46% | 82.00% |
| random_ortho_same_angle (g=2.00) | 77.87% | 104.26% |
| oracle_1to3 | 34.23% | 67.03% |

## Part B — 3 Separate Era Models (`M1`, `M2`, `M3` anchored to `BEST_core`, SO(384) Latents)

**Lie-algebra geometry (`so(384)`):** `||log R12||_F = 29.15`, `||log R23||_F = 25.90`, `||log R13||_F = 31.52` | `cos(log R12, log R23) = -0.038` | `cos(log R12, log R13) = +0.121` | `triangle ratio = 0.573`.

### B1. Latent Interpolation (`M1 -> M2` via `R_{1->3}^alpha`)

| Method | Val CER | Val WER |
|---|---:|---:|
| own_M2 | 38.60% | 71.82% |
| raw (M1 -> M2) | 50.20% | 81.94% |
| geodesic_half R13^0.5 (M1 -> M2) | 50.09% | 82.73% |
| geodesic_cal R13^0.48 (M1 -> M2) | 50.01% | 82.66% |
| full R13 (M1 -> M2) | 53.98% | 86.34% |
| oracle R12 (M1 -> M2) | 50.73% | 83.45% |

### B2. Latent Extrapolation (`M2 -> M3` applying `R_{1->2}` onto `M2`)

| Method | Val CER | Val WER |
|---|---:|---:|
| own_M3 | 44.84% | 76.73% |
| raw (M2 -> M3) | 39.36% | 73.05% |
| extrap R12 (M2 -> M3) | 44.18% | 76.66% |
| extrap R12^1.07 (M2 -> M3) | 45.06% | 77.82% |
| extrap_rot_only R12 (M2 -> M3) | 44.87% | 77.02% |
| oracle R23 (M2 -> M3) | 39.91% | 73.27% |

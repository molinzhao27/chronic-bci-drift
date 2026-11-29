# End-to-End Shared Low-Rank Lie-Algebra Drift Manifold on SO(256) (T12)

- **Strictly causal split:** Past days `0..15` learn shared Lie generators $\{B_1,\dots,B_r\}$; unseen future days `16..23` (142 val trials) traverse ONLY the $r$ scalar coordinates starting from $c_{15}$.
- **Raw unadapted M0 on unseen future days:** CER `70.63%` (WER `96.96%`).

## Rank `r=4` (`4` coupled scalars/day vs `33,152` full SO(256))

- **Past val CER (days 0..15):** `38.28%` | Mean `||log Q||_F = 16.44` (down from `~25` noisy independent fit!)
- **Clean Physics (24d):** $\beta_{\text{geo}} = 1.25$, $\beta_{\text{shift}} = 1.43$, $\beta_{\text{scale}} = 1.31$ | lag-1 cos `+0.073` | `d(0->1) = 0.63` → `d(0->23) = 16.53`
- **Unseen Future Subspace Ceiling (`d16..23`):** Hold `c15` = `51.50%` | **Coupled (4p) = `46.03%`** | **Decoupled (12p) = `47.29%`** | Random (4p) = `51.75%`

### Few-Shot Supervised Traversal (`d16..23`, start = `c15`)

| Shots $N$/day | Coupled (4p) | Decoupled (12p) | Random (4p) | Full SO(256) (33k p) |
|---:|---:|---:|---:|---:|
| 1 | **51.15%** | **51.60%** | 57.40% | 62.47% |
| 3 | **49.74%** | **50.26%** | 53.14% | 59.67% |
| 5 | **47.90%** | **50.49%** | 53.29% | 59.01% |
| 10 | **47.34%** | **48.30%** | 53.26% | 55.03% |
| 20 | **46.71%** | **47.42%** | 51.47% | 54.12% |
| 50 | **46.69%** | **47.39%** | 51.37% | 47.69% |

### Zero-Label Unsupervised Traversal (`d16..23`, start = `c15`)

| Method | Future Val CER | Future Val WER | Delta vs Hold `c15` |
|---|---:|---:|---:|
| hold_c15 (0 steps) | 51.50% | 86.50% | +0.00 pp |
| moment_match · coupled_r4 | 71.82% | 99.15% | +20.32 pp |
| pseudo_ctc · coupled_r4 | 49.79% | 85.40% | -1.71 pp |
| mm+pseudo_ctc · coupled_r4 | 71.14% | 99.15% | +19.64 pp |
| moment_match · decoupled_r4 | 71.62% | 99.51% | +20.12 pp |
| pseudo_ctc · decoupled_r4 | 50.42% | 85.89% | -1.08 pp |
| mm+pseudo_ctc · decoupled_r4 | 71.39% | 98.18% | +19.89 pp |
| moment_match · random_r4 | 51.93% | 87.47% | +0.43 pp |
| pseudo_ctc · random_r4 | 51.37% | 86.98% | -0.13 pp |
| mm+pseudo_ctc · random_r4 | 51.73% | 88.08% | +0.23 pp |
| moment_match · full_so256 | 53.34% | 88.69% | +1.84 pp |
| pseudo_ctc · full_so256 | 50.01% | 83.33% | -1.49 pp |
| mm+pseudo_ctc · full_so256 | 53.04% | 87.59% | +1.54 pp |

## Rank `r=8` (`8` coupled scalars/day vs `33,152` full SO(256))

- **Past val CER (days 0..15):** `37.98%` | Mean `||log Q||_F = 15.08` (down from `~25` noisy independent fit!)
- **Clean Physics (24d):** $\beta_{\text{geo}} = 0.92$, $\beta_{\text{shift}} = 1.26$, $\beta_{\text{scale}} = 1.06$ | lag-1 cos `-0.345` | `d(0->1) = 1.88` → `d(0->23) = 14.11`
- **Unseen Future Subspace Ceiling (`d16..23`):** Hold `c15` = `50.54%` | **Coupled (8p) = `46.89%`** | **Decoupled (24p) = `47.87%`** | Random (8p) = `51.12%`

### Few-Shot Supervised Traversal (`d16..23`, start = `c15`)

| Shots $N$/day | Coupled (8p) | Decoupled (24p) | Random (8p) | Full SO(256) (33k p) |
|---:|---:|---:|---:|---:|
| 1 | **54.52%** | **55.51%** | 57.70% | 60.93% |
| 3 | **50.79%** | **51.45%** | 53.87% | 59.36% |
| 5 | **49.91%** | **49.11%** | 54.98% | 57.57% |
| 10 | **48.80%** | **49.28%** | 53.09% | 54.73% |
| 20 | **47.39%** | **47.57%** | 50.92% | 53.64% |
| 50 | **46.79%** | **46.79%** | 50.29% | 48.27% |

### Zero-Label Unsupervised Traversal (`d16..23`, start = `c15`)

| Method | Future Val CER | Future Val WER | Delta vs Hold `c15` |
|---|---:|---:|---:|
| hold_c15 (0 steps) | 50.54% | 85.64% | +0.00 pp |
| moment_match · coupled_r8 | 67.94% | 96.11% | +17.39 pp |
| pseudo_ctc · coupled_r8 | 50.39% | 85.64% | -0.15 pp |
| mm+pseudo_ctc · coupled_r8 | 66.15% | 95.50% | +15.60 pp |
| moment_match · decoupled_r8 | 68.14% | 96.72% | +17.60 pp |
| pseudo_ctc · decoupled_r8 | 50.16% | 85.16% | -0.38 pp |
| mm+pseudo_ctc · decoupled_r8 | 68.36% | 95.99% | +17.82 pp |
| moment_match · random_r8 | 52.84% | 86.13% | +2.29 pp |
| pseudo_ctc · random_r8 | 50.97% | 85.52% | +0.43 pp |
| mm+pseudo_ctc · random_r8 | 52.16% | 85.77% | +1.61 pp |
| moment_match · full_so256 | 53.06% | 85.77% | +2.52 pp |
| pseudo_ctc · full_so256 | 50.19% | 84.06% | -0.35 pp |
| mm+pseudo_ctc · full_so256 | 53.67% | 85.28% | +3.13 pp |


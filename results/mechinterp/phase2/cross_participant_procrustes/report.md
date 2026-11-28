# Cross-Participant Plato's Key (Procrustes) Swap: T15 <-> T12

Shared anchor pairs (`T15[val]` <-> `T12[train]`): **230** (227 unique sentences). Disjoint causal eval: **100** `T12[val]` trials (`T12 -> T15`) and **100** `T15[val]` trials (`T15 -> T12`). Speaking-rate ratio (`T15/T12` patches): **2.79x**. Greedy decoding, `fp32` on `mps`.

## Own baselines (disjoint eval slices)

| run | dataset | WER | cWER | exact | derailed | shuffled cWER | median patches |
|---|---|---:|---:|---:|---:|---:|---:|
| T12_B_ssl_aero-ar_s42 | willett_2023_text | 0.378 | 0.368 | 0.270 | 0.030 | 0.980 | 55.0 |
| B_ssl_s42 | brandman_2024_text | 0.377 | 0.376 | 0.250 | 0.050 | 0.975 | 151.5 |
| B_ssl_s43 | brandman_2024_text | 0.292 | 0.292 | 0.270 | 0.010 | 0.976 | 151.5 |

## Held-out anchor alignment across layers (80/20 split of shared sentences)

| pair | layer | method | anchor R² | cos_c | norm_ratio |
|---|---:|---|---:|---:|---:|
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | raw | -0.738 | 0.115 | 0.872 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | mean_scale | -0.810 | 0.115 | 0.997 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_unif | 0.029 | 0.253 | 0.314 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_unif_vnorm | -0.584 | 0.253 | 0.997 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | ridge_unif | 0.072 | 0.310 | 0.277 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_dtw | -0.066 | 0.261 | 0.539 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_dtw_vnorm | -0.538 | 0.261 | 0.972 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | ridge_dtw | -0.050 | 0.304 | 0.589 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | raw | -0.748 | 0.172 | 0.993 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | mean_scale | -0.658 | 0.172 | 0.999 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | procrustes_unif | 0.045 | 0.246 | 0.354 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | procrustes_unif_vnorm | -0.512 | 0.246 | 0.999 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | ridge_unif | 0.123 | 0.345 | 0.403 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | procrustes_dtw | -0.045 | 0.249 | 0.569 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | procrustes_dtw_vnorm | -0.494 | 0.249 | 0.990 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L9 | ridge_dtw | -0.009 | 0.300 | 0.610 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | raw | -0.662 | 0.210 | 0.988 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | mean_scale | -0.581 | 0.210 | 1.000 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | procrustes_unif | 0.070 | 0.289 | 0.396 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | procrustes_unif_vnorm | -0.425 | 0.289 | 1.000 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | ridge_unif | 0.175 | 0.415 | 0.460 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | procrustes_dtw | -0.023 | 0.290 | 0.612 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | procrustes_dtw_vnorm | -0.413 | 0.290 | 0.992 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L14 | ridge_dtw | 0.034 | 0.349 | 0.645 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | raw | -1.285 | 0.115 | 1.147 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | mean_scale | -0.821 | 0.115 | 1.003 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_unif | 0.028 | 0.253 | 0.315 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_unif_vnorm | -0.594 | 0.253 | 1.003 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | ridge_unif | 0.087 | 0.339 | 0.362 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_dtw | -0.088 | 0.261 | 0.571 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_dtw_vnorm | -0.629 | 0.261 | 1.029 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | ridge_dtw | -0.030 | 0.332 | 0.601 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | raw | -0.772 | 0.172 | 1.007 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | mean_scale | -0.662 | 0.172 | 1.001 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | procrustes_unif | 0.046 | 0.246 | 0.355 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | procrustes_unif_vnorm | -0.516 | 0.246 | 1.001 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | ridge_unif | 0.147 | 0.358 | 0.432 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | procrustes_dtw | -0.052 | 0.249 | 0.580 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | procrustes_dtw_vnorm | -0.523 | 0.249 | 1.010 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L9 | ridge_dtw | 0.051 | 0.342 | 0.629 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | raw | -0.703 | 0.210 | 1.012 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | mean_scale | -0.582 | 0.210 | 1.000 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | procrustes_unif | 0.070 | 0.289 | 0.397 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | procrustes_unif_vnorm | -0.425 | 0.289 | 1.000 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | ridge_unif | 0.189 | 0.411 | 0.478 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | procrustes_dtw | -0.029 | 0.290 | 0.621 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | procrustes_dtw_vnorm | -0.435 | 0.290 | 1.008 |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L14 | ridge_dtw | 0.087 | 0.384 | 0.663 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | raw | -1.048 | 0.057 | 0.824 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | mean_scale | -0.903 | 0.057 | 1.003 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | procrustes_unif | 0.033 | 0.256 | 0.330 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | procrustes_unif_vnorm | -0.571 | 0.256 | 1.003 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | ridge_unif | 0.078 | 0.311 | 0.285 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | procrustes_dtw | -0.062 | 0.260 | 0.550 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | procrustes_dtw_vnorm | -0.531 | 0.260 | 0.981 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | ridge_dtw | -0.038 | 0.303 | 0.597 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | raw | -0.743 | 0.129 | 0.879 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | mean_scale | -0.744 | 0.129 | 0.997 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | procrustes_unif | 0.048 | 0.259 | 0.396 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | procrustes_unif_vnorm | -0.476 | 0.259 | 0.997 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | ridge_unif | 0.134 | 0.354 | 0.418 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | procrustes_dtw | -0.036 | 0.264 | 0.588 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | procrustes_dtw_vnorm | -0.457 | 0.264 | 0.989 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L9 | ridge_dtw | 0.040 | 0.321 | 0.588 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | raw | -0.873 | 0.144 | 0.961 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | mean_scale | -0.714 | 0.144 | 0.999 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | procrustes_unif | 0.068 | 0.288 | 0.409 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | procrustes_unif_vnorm | -0.421 | 0.288 | 0.999 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | ridge_unif | 0.167 | 0.402 | 0.451 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | procrustes_dtw | -0.022 | 0.289 | 0.613 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | procrustes_dtw_vnorm | -0.412 | 0.289 | 0.992 |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L14 | ridge_dtw | 0.047 | 0.346 | 0.622 |

## Causal zero-shot cross-participant decoding (donor brain -> recipient decoder)

| pair | layer | method | pace | anchor R² | WER | cWER | exact | shuf cWER | retained (vs donor) |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | raw | native | -0.738 | 0.724 | 0.718 | 0.020 | 0.980 | 0.43 [0.35, 0.51] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | mean_scale | native | -0.810 | 0.708 | 0.701 | 0.020 | 0.982 | 0.46 [0.38, 0.54] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_dtw_vnorm | native | -0.538 | 0.761 | 0.755 | 0.000 | 0.976 | 0.36 [0.30, 0.43] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | raw | matched | -0.738 | 0.630 | 0.600 | 0.110 | 0.985 | 0.63 [0.54, 0.72] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | mean_scale | matched | -0.810 | 0.635 | 0.605 | 0.130 | 0.982 | 0.62 [0.52, 0.72] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_unif_vnorm | matched | -0.584 | 0.830 | 0.785 | 0.020 | 0.982 | 0.32 [0.25, 0.40] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_dtw_vnorm | matched | -0.538 | 0.652 | 0.625 | 0.090 | 0.982 | 0.58 [0.50, 0.67] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | procrustes_dtw | matched | -0.066 | 0.691 | 0.671 | 0.080 | 0.976 | 0.50 [0.42, 0.59] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s42 | L0 | ridge_dtw | matched | -0.050 | 0.689 | 0.661 | 0.050 | 0.980 | 0.52 [0.44, 0.60] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | raw | native | -1.285 | 1.216 | 0.939 | 0.000 | 0.987 | 0.08 [0.03, 0.14] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | mean_scale | native | -0.821 | 1.489 | 0.972 | 0.000 | 0.994 | 0.04 [0.01, 0.06] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_dtw_vnorm | native | -0.629 | 1.131 | 0.930 | 0.000 | 0.986 | 0.09 [0.05, 0.14] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | raw | matched | -1.285 | 0.519 | 0.515 | 0.140 | 0.975 | 0.77 [0.69, 0.85] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | mean_scale | matched | -0.821 | 0.617 | 0.595 | 0.110 | 0.978 | 0.64 [0.55, 0.73] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_unif_vnorm | matched | -0.594 | 0.670 | 0.669 | 0.030 | 0.975 | 0.51 [0.44, 0.59] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_dtw_vnorm | matched | -0.629 | 0.535 | 0.531 | 0.100 | 0.975 | 0.74 [0.67, 0.83] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | procrustes_dtw | matched | -0.088 | 0.621 | 0.603 | 0.080 | 0.975 | 0.62 [0.54, 0.71] |
| B_ssl_s42 -> T12_B_ssl_aero-ar_s42 | L0 | ridge_dtw | matched | -0.030 | 0.652 | 0.645 | 0.050 | 0.975 | 0.55 [0.47, 0.64] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | raw | matched | -1.048 | 1.761 | 0.995 | 0.000 | 0.992 | -0.01 [-0.02, 0.01] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | mean_scale | matched | -0.903 | 0.758 | 0.718 | 0.000 | 0.987 | 0.44 [0.37, 0.52] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | procrustes_dtw_vnorm | matched | -0.531 | 0.612 | 0.610 | 0.030 | 0.983 | 0.61 [0.54, 0.69] |
| T12_B_ssl_aero-ar_s42 -> B_ssl_s43 | L0 | ridge_dtw | matched | -0.038 | 0.682 | 0.664 | 0.040 | 0.985 | 0.52 [0.44, 0.60] |

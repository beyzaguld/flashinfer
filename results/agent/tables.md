
### T1. Geometric-mean kernel-time speedup over the best flat FlashInfer decode (cc/tc), per grid

Grids: A = shared ratio x batch (depth 1), B = depth x branching, C = parallel generation (G prompts x n), T = random agent traces (all seeds). win/loss = share of configs where ours_all is >5% faster / slower than flat.

| grid | heads | configs | FA_best | FI_cascade_stock | FI_cascade_FA2 | ours_all | ours_best | oracle | ours_all_win | ours_all_loss | max_ours | min_ours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | GQA4 | 180 | 0.74 | 0.49 | 1.10 | 1.16 | 1.17 | 1.27 | 42% | 38% | 7.10 | 0.56 |
| A | MHA | 176 | 0.70 | 1.12 | 1.29 | 1.35 | 1.36 | 1.40 | 45% | 20% | 14.25 | 0.73 |
| B | GQA4 | 84 | 0.75 | 0.43 | 1.09 | 1.21 | 1.23 | 1.23 | 57% | 1% | 1.80 | 0.95 |
| B | MHA | 40 | 0.76 | 1.00 | 1.15 | 1.18 | 1.19 | 1.19 | 60% | 0% | 1.82 | 1.00 |
| C | GQA4 | 36 | 0.75 | 0.51 | 0.86 | 0.95 | 0.95 | 1.07 | 25% | 53% | 1.82 | 0.68 |
| C | GQA8 | 36 | 0.72 | 0.29 | 0.77 | 0.77 | 0.78 | 1.01 | 8% | 89% | 1.17 | 0.55 |
| T | GQA4 | 300 | 0.69 | 0.42 | 0.95 | 0.94 | 0.98 | 1.12 | 29% | 62% | 2.53 | 0.53 |
| T | MHA | 60 | 0.64 | 0.93 | 1.12 | 1.15 | 1.17 | 1.22 | 50% | 22% | 2.34 | 0.67 |


### T2. Absolute kernel times (us), GQA-4, depth 1, mean context 4096, constant unique lengths

flatdup = same flat decode but every request has a private copy of the prefix pages (no L2 sharing). fa3_padded = FA3 on a contiguous padded cache (prefix duplicated), fa2_paged = FA2 paged-256 with prefix blocks shared.

| bs | r | flat_cc | flat_tc | flatdup | fa3_padded | fa2_paged | ml_stock | ml_fa2 | ours_all |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.00 | 195.8 | 197.5 | 196.1 | 192.0 | 195.4 | nan | nan | nan |
| 16 | 0.25 | 157.2 | 157.7 | 195.0 | 191.4 | 155.4 | 257.9 | 167.9 | 166.7 |
| 16 | 0.50 | 114.7 | 117.2 | 196.4 | 191.5 | 114.9 | 205.9 | 128.2 | 127.5 |
| 16 | 0.75 | 92.4 | 84.2 | 195.9 | 191.4 | 97.6 | 147.0 | 90.4 | 89.3 |
| 16 | 0.90 | 86.8 | 60.9 | 195.8 | 191.9 | 81.4 | 114.6 | 63.2 | 60.4 |
| 16 | 0.95 | 87.2 | 52.0 | 195.3 | 191.6 | 72.2 | 100.4 | 52.2 | 50.6 |
| 16 | 0.99 | 87.3 | 45.3 | 196.1 | 191.8 | 72.3 | 87.2 | 38.7 | 37.2 |
| 64 | 0.00 | 715.3 | 710.7 | 715.0 | 711.2 | 704.2 | nan | nan | nan |
| 64 | 0.25 | 552.2 | 555.4 | 716.6 | 710.2 | 575.9 | 1603.0 | 558.9 | 559.7 |
| 64 | 0.50 | 384.7 | 412.7 | 714.2 | 710.5 | 457.4 | 1041.6 | 390.6 | 391.9 |
| 64 | 0.75 | 338.1 | 273.5 | 714.2 | 710.4 | 344.1 | 518.9 | 221.6 | 221.8 |
| 64 | 0.90 | 338.9 | 187.8 | 714.3 | 709.5 | 286.1 | 233.5 | 125.0 | 125.2 |
| 64 | 0.95 | 341.2 | 157.9 | 712.3 | 711.0 | 265.4 | 189.1 | 88.5 | 89.3 |
| 64 | 0.99 | 339.2 | 131.5 | 714.3 | 709.7 | 263.0 | 130.9 | 56.9 | 49.2 |
| 256 | 0.00 | 2826.4 | 2763.0 | 2763.8 | 2786.5 | 2754.8 | nan | nan | nan |
| 256 | 0.25 | 2238.4 | 2113.3 | 2755.7 | 2788.9 | 2178.9 | 8622.9 | 2124.4 | 2119.5 |
| 256 | 0.50 | 1614.9 | 1470.7 | 2764.3 | 2786.5 | 1620.1 | 5770.2 | 1455.7 | 1448.6 |
| 256 | 0.75 | 1264.1 | 902.0 | 2769.1 | 2790.4 | 1186.8 | 2858.4 | 792.2 | 780.9 |
| 256 | 0.90 | 1276.6 | 635.0 | 2763.8 | 2783.2 | 999.5 | 1158.3 | 388.3 | 377.2 |
| 256 | 0.95 | 1285.2 | 559.7 | 2766.2 | 2783.5 | 924.2 | 614.1 | 253.1 | 243.0 |
| 256 | 0.99 | 1300.3 | 508.0 | 2765.5 | 2781.9 | 896.5 | 305.9 | 147.3 | 128.4 |


### T3. Fused single-launch cascade vs FlashInfer's multi-level wrapper at the same plan (all tree levels), grid B

Ratio = FlashInfer MultiLevelCascade time / ours (both materialize every tree node), geometric mean over branching factors, batch sizes and skews.

| heads | r | depth | configs | launches_FI | ours_vs_FI_ML_FA2 | ours_vs_FI_ML_stock |
|---|---|---|---|---|---|---|
| GQA4 | 0.50 | 1 | 4 | 2 | 1.09 | 3.29 |
| GQA4 | 0.50 | 2 | 16 | 3 | 1.10 | 3.22 |
| GQA4 | 0.50 | 3 | 14 | 4 | 1.12 | 3.31 |
| GQA4 | 0.50 | 4 | 8 | 5 | 1.14 | 3.21 |
| GQA4 | 0.90 | 1 | 4 | 2 | 1.07 | 2.44 |
| GQA4 | 0.90 | 2 | 16 | 3 | 1.14 | 2.27 |
| GQA4 | 0.90 | 3 | 14 | 4 | 1.19 | 2.55 |
| GQA4 | 0.90 | 4 | 8 | 5 | 1.24 | 2.37 |
| MHA | 0.50 | 1 | 2 | 2 | 1.00 | 1.15 |
| MHA | 0.50 | 2 | 8 | 3 | 1.02 | 1.14 |
| MHA | 0.50 | 3 | 6 | 4 | 1.02 | 1.13 |
| MHA | 0.50 | 4 | 4 | 5 | 1.03 | 1.13 |
| MHA | 0.90 | 1 | 2 | 2 | 1.02 | 1.37 |
| MHA | 0.90 | 2 | 8 | 3 | 1.04 | 1.27 |
| MHA | 0.90 | 3 | 6 | 4 | 1.06 | 1.20 |
| MHA | 0.90 | 4 | 4 | 5 | 1.07 | 1.17 |


### T4. Parallel generation (paper Sec. 4.4 setting) at kernel level, GQA-4 (Llama-3.1-8B)

G = bs/n prompts of P tokens, n samples each, unique suffix mean 256 (skewed). Speedups vs flat decode (x). ours_best = best of all our plans (incl. the n_v>=2 threshold plans and FA3 template); sel_x = plan chosen by the cost model among the measured candidates (in-sample).

| bs | P | n | flat | stock_x | ours_all_x | ours_best_x | sel_x | ours_best_name |
|---|---|---|---|---|---|---|---|---|
| 16.00 | 256.00 | 1.00 | 37.84 | 0.44 | 0.73 | 0.73 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 256.00 | 2.00 | 30.82 | 0.43 | 0.72 | 0.72 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 256.00 | 4.00 | 27.52 | 0.43 | 0.71 | 0.71 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 256.00 | 8.00 | 25.60 | 0.42 | 0.69 | 0.69 | 0.89 | OURS-all-fa3-cc |
| 16.00 | 256.00 | 16.00 | 24.62 | 0.40 | 0.68 | 0.68 | 0.88 | OURS-all-fa2-cc |
| 16.00 | 1024.00 | 1.00 | 76.61 | 0.57 | 0.86 | 0.86 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 1024.00 | 2.00 | 52.67 | 0.54 | 0.80 | 0.80 | 0.93 | OURS-all-fa2-cc |
| 16.00 | 1024.00 | 4.00 | 39.12 | 0.50 | 0.75 | 0.75 | 0.88 | OURS-all-fa2-cc |
| 16.00 | 1024.00 | 8.00 | 35.99 | 0.50 | 0.84 | 0.84 | 0.93 | OURS-all-fa2-cc |
| 16.00 | 1024.00 | 16.00 | 35.28 | 0.50 | 0.90 | 0.90 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 4096.00 | 1.00 | 208.02 | 0.61 | 0.96 | 0.96 | 0.99 | OURS-all-fa2-cc |
| 16.00 | 4096.00 | 2.00 | 121.94 | 0.61 | 0.92 | 0.92 | 0.98 | OURS-all-fa2-cc |
| 16.00 | 4096.00 | 4.00 | 81.47 | 0.65 | 0.92 | 0.92 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 4096.00 | 8.00 | 66.18 | 0.56 | 1.00 | 1.00 | 1.00 | OURS-all-fa2-cc |
| 16.00 | 4096.00 | 16.00 | 57.70 | 0.51 | 1.09 | 1.09 | 1.09 | OURS-all-fa2-cc |
| 64.00 | 256.00 | 1.00 | 112.57 | 0.40 | 0.89 | 0.89 | 0.86 | OURS-all-fa2-cc |
| 64.00 | 256.00 | 2.00 | 90.63 | 0.41 | 0.88 | 0.88 | 0.82 | OURS-all-fa2-cc |
| 64.00 | 256.00 | 4.00 | 80.56 | 0.42 | 0.83 | 0.83 | 0.81 | OURS-all-fa2-cc |
| 64.00 | 256.00 | 8.00 | 74.70 | 0.42 | 0.82 | 0.82 | 0.78 | OURS-all-fa2-cc |
| 64.00 | 256.00 | 16.00 | 72.45 | 0.43 | 0.83 | 0.87 | 0.78 | OURS-all-fa3-cc |
| 64.00 | 256.00 | 32.00 | 69.70 | 0.41 | 0.80 | 0.85 | 0.76 | OURS-all-fa3-cc |
| 64.00 | 256.00 | 64.00 | 69.76 | 0.41 | 0.80 | 0.85 | 0.76 | OURS-all-fa3-cc |
| 64.00 | 1024.00 | 1.00 | 242.94 | 0.40 | 0.96 | 0.96 | 0.93 | OURS-all-fa2-cc |
| 64.00 | 1024.00 | 2.00 | 169.34 | 0.52 | 1.01 | 1.01 | 0.96 | OURS-all-fa2-cc |
| 64.00 | 1024.00 | 4.00 | 132.68 | 0.55 | 1.00 | 1.00 | 1.00 | OURS-all-fa2-cc |
| 64.00 | 1024.00 | 8.00 | 114.64 | 0.57 | 1.05 | 1.05 | 1.05 | OURS-all-fa2-cc |
| 64.00 | 1024.00 | 16.00 | 108.57 | 0.59 | 1.10 | 1.13 | 1.10 | OURS-all-fa3-cc |
| 64.00 | 1024.00 | 32.00 | 106.69 | 0.59 | 1.17 | 1.17 | 0.96 | OURS-all-fa2-cc |
| 64.00 | 1024.00 | 64.00 | 105.65 | 0.59 | 1.20 | 1.20 | 0.99 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 1.00 | 761.78 | 0.33 | 0.99 | 0.99 | 0.98 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 2.00 | 434.37 | 0.51 | 1.02 | 1.02 | 0.97 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 4.00 | 263.82 | 0.59 | 1.01 | 1.01 | 1.01 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 8.00 | 212.48 | 0.70 | 1.20 | 1.20 | 1.20 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 16.00 | 198.08 | 0.85 | 1.46 | 1.46 | 1.46 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 32.00 | 185.91 | 0.83 | 1.65 | 1.65 | 1.65 | OURS-all-fa2-cc |
| 64.00 | 4096.00 | 64.00 | 180.98 | 0.81 | 1.82 | 1.82 | 1.82 | OURS-all-fa2-cc |


### T5. Host plan() overhead and per-decode-step cost (plan once + 32 layers x kernel)

| grid | heads | plan_flat_us | plan_ours_us | plan_FI_ML_stock_us | kernel_speedup_ours | step_speedup_ours | step_speedup_FI_ML |
|---|---|---|---|---|---|---|---|
| A | GQA4 | 107.64 | 253.18 | 572.97 | 1.16 | 1.10 | 0.46 |
| A | MHA | 106.38 | 252.32 | 581.21 | 1.35 | 1.31 | 1.05 |
| B | GQA4 | 130.62 | 267.11 | 1258.52 | 1.21 | 1.19 | 0.42 |
| B | MHA | 110.34 | 256.33 | 986.93 | 1.18 | 1.18 | 0.97 |
| C | GQA4 | 105.63 | 255.35 | 694.51 | 0.95 | 0.90 | 0.48 |
| C | GQA8 | 105.67 | 256.61 | 587.94 | 0.77 | 0.72 | 0.27 |
| T | GQA4 | 103.40 | 252.27 | 887.58 | 0.94 | 0.89 | 0.38 |
| T | MHA | 103.12 | 250.43 | 855.96 | 1.15 | 1.12 | 0.84 |


### T6b. Effect of unique-length skew (grid A, r > 0)

FI_flat_vs_FA2_paged > 1 means FlashInfer's flat (load-balanced) decode is faster than FA2 paged on the same shared-block cache.

| heads | T | dist | configs | ours_all_vs_flat | FI_flat_vs_FA2_paged | FI_flat_vs_FA3_padded | tc_vs_cc_flat |
|---|---|---|---|---|---|---|---|
| GQA4 | 1024 | constant | 24 | 0.96 | 1.32 | 2.12 | 1.19 |
| GQA4 | 1024 | skewed | 24 | 0.91 | 1.43 | 2.34 | 1.23 |
| GQA4 | 4096 | constant | 42 | 1.17 | 1.28 | 2.55 | 1.36 |
| GQA4 | 4096 | skewed | 42 | 1.18 | 1.50 | 2.80 | 1.44 |
| GQA4 | 16384 | constant | 24 | 1.40 | 1.24 | 2.53 | 1.39 |
| GQA4 | 16384 | skewed | 24 | 1.41 | 1.43 | 2.75 | 1.44 |
| MHA | 1024 | constant | 24 | 1.08 | 1.56 | 2.87 | 0.85 |
| MHA | 1024 | skewed | 24 | 1.10 | 1.53 | 3.00 | 0.92 |
| MHA | 4096 | constant | 42 | 1.34 | 1.39 | 2.90 | 0.93 |
| MHA | 4096 | skewed | 42 | 1.40 | 1.43 | 2.99 | 0.99 |
| MHA | 16384 | constant | 22 | 1.62 | 1.32 | 2.58 | 0.97 |
| MHA | 16384 | skewed | 22 | 1.69 | 1.42 | 2.74 | 1.15 |


### T6. Append / multi-turn prefill (qo new tokens per request) with shared prefix, GQA-4

flat = best of FlashInfer paged prefill FA2/FA3 template.

| qo | r | bs | depth | dist | flat | flat_kind | stock_x | FI_ML_FA2_x | ours_x | ours_best_x |
|---|---|---|---|---|---|---|---|---|---|---|
| 16.00 | 0.50 | 4.00 | 1.00 | constant | 53.04 | FI-flat-fa2 | 0.57 | 0.75 | 0.74 | 0.74 |
| 16.00 | 0.50 | 4.00 | 1.00 | skewed | 53.48 | FI-flat-fa2 | 0.38 | 0.76 | 0.74 | 0.74 |
| 16.00 | 0.50 | 16.00 | 1.00 | constant | 136.13 | FI-flat-fa2 | 0.63 | 0.72 | 0.80 | 0.80 |
| 16.00 | 0.50 | 16.00 | 1.00 | skewed | 137.56 | FI-flat-fa2 | 0.46 | 0.74 | 0.81 | 0.81 |
| 16.00 | 0.50 | 64.00 | 1.00 | constant | 473.30 | FI-flat-fa2 | 0.42 | 0.93 | 1.02 | 1.02 |
| 16.00 | 0.50 | 64.00 | 1.00 | skewed | 868.27 | FI-flat-fa2 | 0.67 | 0.92 | 1.02 | 1.02 |
| 16.00 | 0.90 | 4.00 | 1.00 | constant | 36.39 | FI-flat-fa2 | 0.46 | 0.67 | 0.70 | 0.70 |
| 16.00 | 0.90 | 4.00 | 1.00 | skewed | 39.49 | FI-flat-fa2 | 0.44 | 0.75 | 0.74 | 0.74 |
| 16.00 | 0.90 | 16.00 | 1.00 | constant | 97.79 | FI-flat-fa2 | 0.82 | 0.72 | 0.83 | 0.83 |
| 16.00 | 0.90 | 16.00 | 1.00 | skewed | 108.36 | FI-flat-fa2 | 0.80 | 0.83 | 0.96 | 0.96 |
| 16.00 | 0.90 | 64.00 | 1.00 | constant | 286.98 | FI-flat-fa2 | 0.85 | 0.89 | 1.20 | 1.20 |
| 16.00 | 0.90 | 64.00 | 1.00 | skewed | 361.44 | FI-flat-fa2 | 0.95 | 0.90 | 1.15 | 1.15 |
| 16.00 | 0.99 | 4.00 | 1.00 | constant | 33.57 | FI-flat-fa2 | 0.43 | 0.79 | 0.78 | 0.78 |
| 16.00 | 0.99 | 4.00 | 1.00 | skewed | 33.48 | FI-flat-fa2 | 0.43 | 0.78 | 0.77 | 0.77 |
| 16.00 | 0.99 | 16.00 | 1.00 | constant | 88.07 | FI-flat-fa2 | 0.97 | 0.93 | 1.06 | 1.06 |
| 16.00 | 0.99 | 16.00 | 1.00 | skewed | 92.16 | FI-flat-fa2 | 0.95 | 0.88 | 1.00 | 1.00 |
| 16.00 | 0.99 | 64.00 | 1.00 | constant | 248.71 | FI-flat-fa2 | 1.12 | 0.94 | 1.42 | 1.42 |
| 16.00 | 0.99 | 64.00 | 1.00 | skewed | 262.43 | FI-flat-fa2 | 1.11 | 0.95 | 1.41 | 1.41 |
| 16.00 | 0.90 | 64.00 | 2.00 | skewed | 374.21 | FI-flat-fa2 | 0.94 | 0.96 | 1.07 | 1.07 |
| 16.00 | 0.90 | 64.00 | 3.00 | skewed | 373.18 | FI-flat-fa2 | 0.78 | 0.96 | 0.88 | 1.03 |
| 128.00 | 0.50 | 4.00 | 1.00 | constant | 87.75 | FI-flat-fa3 | 0.86 | 0.42 | 0.89 | 0.89 |
| 128.00 | 0.50 | 4.00 | 1.00 | skewed | 140.48 | FI-flat-fa3 | 0.93 | 0.70 | 1.00 | 1.00 |
| 128.00 | 0.50 | 16.00 | 1.00 | constant | 306.92 | FI-flat-fa3 | 0.87 | 0.63 | 0.86 | 0.86 |
| 128.00 | 0.50 | 16.00 | 1.00 | skewed | 414.59 | FI-flat-fa3 | 0.92 | 0.52 | 0.94 | 0.94 |
| 128.00 | 0.50 | 64.00 | 1.00 | constant | 1493.13 | FI-flat-fa3 | 0.83 | 0.83 | 1.02 | 1.02 |
| 128.00 | 0.50 | 64.00 | 1.00 | skewed | 1828.84 | FI-flat-fa3 | 0.91 | 0.67 | 0.91 | 0.91 |
| 128.00 | 0.90 | 4.00 | 1.00 | constant | 77.31 | FI-flat-fa3 | 0.85 | 0.37 | 0.85 | 0.85 |
| 128.00 | 0.90 | 4.00 | 1.00 | skewed | 90.13 | FI-flat-fa3 | 0.89 | 0.46 | 0.88 | 0.88 |
| 128.00 | 0.90 | 16.00 | 1.00 | constant | 286.88 | FI-flat-fa3 | 0.86 | 0.57 | 0.87 | 0.87 |
| 128.00 | 0.90 | 16.00 | 1.00 | skewed | 316.13 | FI-flat-fa3 | 0.89 | 0.56 | 0.89 | 0.89 |
| 128.00 | 0.90 | 64.00 | 1.00 | constant | 1146.11 | FI-flat-fa3 | 0.87 | 0.60 | 0.90 | 0.90 |
| 128.00 | 0.90 | 64.00 | 1.00 | skewed | 1174.42 | FI-flat-fa3 | 0.85 | 0.55 | 0.86 | 0.86 |
| 128.00 | 0.99 | 4.00 | 1.00 | constant | 78.92 | FI-flat-fa3 | 0.86 | 0.46 | 0.87 | 0.87 |
| 128.00 | 0.99 | 4.00 | 1.00 | skewed | 78.65 | FI-flat-fa3 | 0.87 | 0.46 | 0.87 | 0.87 |
| 128.00 | 0.99 | 16.00 | 1.00 | constant | 288.09 | FI-flat-fa3 | 0.85 | 0.56 | 0.88 | 0.88 |
| 128.00 | 0.99 | 16.00 | 1.00 | skewed | 290.02 | FI-flat-fa3 | 0.86 | 0.56 | 0.89 | 0.89 |
| 128.00 | 0.99 | 64.00 | 1.00 | constant | 1141.22 | FI-flat-fa3 | 0.88 | 0.58 | 0.90 | 0.90 |
| 128.00 | 0.99 | 64.00 | 1.00 | skewed | 1134.37 | FI-flat-fa3 | 0.87 | 0.57 | 0.88 | 0.88 |
| 128.00 | 0.90 | 64.00 | 2.00 | skewed | 1176.34 | FI-flat-fa3 | 0.87 | 0.60 | 0.72 | 0.87 |
| 128.00 | 0.90 | 64.00 | 3.00 | skewed | 1213.10 | FI-flat-fa3 | 0.86 | 0.62 | 0.68 | 0.88 |


### T7. Fitted cost-model coefficients (physical units)

us/MB of KV per layer: 1/(value) = effective bandwidth (0.65 us/MB = 1.5 TB/s). Redundant re-reads (served from L2) are much cheaper than distinct reads.

| model | kind | const_flat [us] | const_fused [us] | R_dist [us/MB] | R_red_small [us/MB] | R_red_big [us/MB] | P_bytes [us/MB] | P_flops [us/TFLOP] | n_states [us] | bs [us] |
|---|---|---|---|---|---|---|---|---|---|---|
| costmodel | cc | 10.9743 | 23.9320 | 0.6506 | 0.1336 | 0.0928 | 0.6820 | 2040.8766 | 0.0093 | 0.1739 |
| costmodel | tc | 12.3419 | 24.7364 | 0.6454 | 0.0806 | 0.0932 | 0.7344 | 2261.2352 | 0.0281 | 0.1373 |
| costmodel_grids | cc | 10.7891 | 21.9638 | 0.6515 | 0.1249 | 0.0893 | 0.6668 | 1826.8772 | 0.0000 | 0.1865 |
| costmodel_grids | tc | 11.9030 | 24.0356 | 0.6454 | 0.0780 | 0.0931 | 0.7105 | 2301.2191 | 0.0000 | 0.1574 |


### T8. Selector evaluation on held-out agent traces (confirmation run: the selector chooses online, plan measured)

GQA-4: seeds 100-299, MHA: seeds 300-359 (never used for fitting). Oracle = fastest of all variants measured for the trace (this run + the exploration run with level/threshold plans). Median selector decision time: 232 us (Python).

| heads | traces | policy | speedup_vs_flat_tc | speedup_vs_flat_best | worst_vs_flat_best | regret_gmean | regret_p90 | within5pct_of_oracle | step_speedup_vs_flat_tc |
|---|---|---|---|---|---|---|---|---|---|
| GQA4 | 200 | flat-cc | 0.75 | 0.73 | 0.22 | 53.4% | 236.4% | 34% | 0.75 |
| GQA4 | 200 | flat-tc | 1.00 | 0.98 | 0.77 | 15.3% | 57.8% | 46% | 1.00 |
| GQA4 | 200 | FA (best of FA3-padded, FA2-paged) | 0.71 | 0.69 | 0.51 | 62.2% | 152.2% | 0% | 0.75 |
| GQA4 | 200 | FI cascade stock (all levels) | 0.41 | 0.40 | 0.24 | 178.8% | 248.7% | 0% | 0.37 |
| GQA4 | 200 | FI cascade FA2 (all levels) | 0.83 | 0.81 | 0.38 | 39.2% | 92.7% | 6% | 0.77 |
| GQA4 | 200 | ours, all nodes (fa2-cc) | 0.95 | 0.93 | 0.51 | 21.7% | 57.1% | 24% | 0.89 |
| GQA4 | 200 | ours, all nodes (fa2-tc) | 0.92 | 0.90 | 0.53 | 24.8% | 57.3% | 12% | 0.88 |
| GQA4 | 200 | selector (grids-only model) | 1.07 | 1.05 | 0.76 | 7.7% | 16.8% | 56% | 1.04 |
| GQA4 | 200 | selector (traces+grids model) | 1.08 | 1.06 | 0.66 | 6.7% | 17.5% | 62% | 1.05 |
| MHA | 60 | flat-cc | 1.01 | 0.95 | 0.67 | 29.5% | 101.3% | 33% | 1.01 |
| MHA | 60 | flat-tc | 1.00 | 0.94 | 0.76 | 31.1% | 108.0% | 30% | 1.00 |
| MHA | 60 | FA (best of FA3-padded, FA2-paged) | 0.68 | 0.64 | 0.41 | 91.9% | 204.3% | 5% | 0.70 |
| MHA | 60 | FI cascade stock (all levels) | 0.97 | 0.90 | 0.50 | 35.7% | 74.5% | 0% | 0.87 |
| MHA | 60 | FI cascade FA2 (all levels) | 1.10 | 1.03 | 0.51 | 19.0% | 40.4% | 17% | 1.05 |
| MHA | 60 | ours, all nodes (fa2-cc) | 1.23 | 1.15 | 0.67 | 6.3% | 24.1% | 73% | 1.19 |
| MHA | 60 | ours, all nodes (fa2-tc) | 1.20 | 1.12 | 0.63 | 9.6% | 29.3% | 55% | 1.16 |
| MHA | 60 | selector (grids-only model) | 1.26 | 1.18 | 0.77 | 4.0% | 10.7% | 75% | 1.23 |
| MHA | 60 | selector (traces+grids model) | 1.26 | 1.18 | 0.77 | 3.9% | 10.4% | 72% | 1.23 |


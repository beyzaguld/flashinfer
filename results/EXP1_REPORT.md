# Experiment 1: Kernel performance under input dynamism (FlashInfer Sec. 4.2 / Fig. 8)

CS58010 Group 2. Run on MareNostrum 5 (ACC), 22 Nov 2026. Raw data: `results/*.csv`. Figures: `results/figures/`.

## 1. Setup

| | Paper | Ours |
|---|---|---|
| GPU | H100 SXM 80 GB (3.35 TB/s) | **H100 64 GB HBM2e** (MN5 ACC, 700 W, 132 SMs, **1.63 TB/s** theoretical, 1.48 TB/s measured copy BW, 744 TFLOP/s measured fp16 GEMM) |
| Software | CUDA 12.4, PyTorch 2.4.0, FlashInfer v0.2 | CUDA 12.4, PyTorch 2.4.0, FlashInfer 0.2.0.post1 |
| Baseline | FlashAttention main @ c1d146c (FA2 + FA3) | Same commit: FA2 2.6.3 and FA3 (`hopper/`, built from c1d146c) |
| Workload | batch 16; constant 1024, uniform 512–1024, Zipf (mean 1024); fp16, head dim 128 | Same. 32 query heads; MHA (32 KV heads), GQA-4 (8), GQA-8 (4). Zipf: truncated power law on [16, 16384] with exponent solved for mean 1024 (CV ≈ 1.95); 10 random batches per distribution |
| Metric | BW utilization (decode), FLOPs utilization (causal prefill) | Same. Normalized by **our GPU's** peaks: 1.63 TB/s and 989 TFLOP/s fp16 dense. `*_vs_h100sxm_datasheet.png` uses the paper's 3.35 TB/s instead |

Timing is GPU kernel time from torch.profiler, summed over all kernels of one call (e.g. split-KV + merge). The L2 cache is flushed before each call and the mean is taken over 50 calls. FlashInfer's `plan()` is not timed, because in serving it runs once per batch and is reused by every layer. All outputs were checked against an fp32 reference (max abs error ≤ 4e-3).

"FlashInfer" in the plots is the faster of FlashInfer's two decode kernels (CUDA-core / tensor-core) and two prefill templates (FA2-style / FA3-style). "FlashAttention" is the fastest of FA2 (contiguous cache), FA2 (paged, page 256) and FA3 (contiguous cache). FA3 at this commit has no paged-KV support. The baseline is picked per batch, so both sides get their best kernel.

## 2. Main result (Fig. 8 reproduction)

![decode](figures/fig8_decode.png)
![prefill](figures/fig8_prefill.png)

Utilization in %, mean over seeds (our GPU's peaks; paper numbers are relative to H100 SXM):

| Kernel | Heads | Dist | Ours FI | Ours FA | **Ours FI/FA (kernel-time speedup)** | Paper FI | Paper FA | Paper FI/FA |
|---|---|---|---|---|---|---|---|---|
| decode | MHA | constant | 86.0 | 85.9 | 1.00 | 73 | 70 | 1.04 |
| decode | MHA | uniform | 81.4 | 82.0 | 0.99 | 65 | 58 | 1.12 |
| decode | MHA | skewed | 82.6 | 75.8 | **1.09** (1.06–1.16) | 73 | 53 | 1.38 |
| decode | GQA-4 | constant | 63.7 | 66.3 | 0.96 | 43 | 43 | 1.00 |
| decode | GQA-4 | uniform | 59.3 | 58.8 | 1.01 | 43 | 36 | 1.19 |
| decode | GQA-4 | skewed | 63.0 | 47.7 | **1.35** (1.17–1.70) | 52 | 35 | 1.49 |
| decode | GQA-8 | constant | 53.8 | 58.6 | 0.92 | 32 | 32 | 1.00 |
| decode | GQA-8 | uniform | 49.5 | 49.9 | 0.99 | 29 | 28 | 1.04 |
| decode | GQA-8 | skewed | 52.4 | 39.0 | **1.36** (1.22–1.62) | 39 | 29 | 1.34 |
| prefill | MHA | constant | 31.9 | 33.6 | 0.95 | 40 | 37 | 1.08 |
| prefill | MHA | uniform | 25.2 | 25.4 | 1.00 | 39 | 34 | 1.15 |
| prefill | MHA | skewed | 54.5 | 45.9 | **1.19** (1.16–1.23) | 48 | 44 | 1.09 |

(The speedup column is the mean of per-batch speedups, with min–max over the 10 batches in brackets.)

**What reproduces**
* **Skewed lengths:** FlashInfer is clearly faster on every skewed batch, 1.09× (MHA) to 1.36× (GQA-8) for decode and 1.19× for prefill. GQA-4 and GQA-8 closely match the paper's ratios (1.35 vs 1.49, 1.36 vs 1.34). This supports the paper's claim that the load-balanced scheduler helps most when sequence lengths are imbalanced.
* **Ranking against each FA version separately:** FlashInfer beats FA2 everywhere in prefill (1.38–1.78×) and in skewed decode (1.36–1.83×). Against FA3 it wins on skewed batches (decode 1.11–1.94×, prefill 1.19×).
* **Absolute decode utilization:** FlashInfer reaches 82–86% of peak BW for MHA, which is higher than the paper's 73%. Our GPU has half the bandwidth, so the kernel is easier to keep memory-bound.

**What does not reproduce**
* **Uniform (512–1024):** we see no gain (0.99–1.01×), while the paper reports 1.04–1.19×. A batch with CV ≈ 0.18 is not imbalanced enough for scheduling to matter, and FA's own split-KV heuristic already handles it.
* **Constant lengths:** FA3 is slightly faster than FlashInfer for GQA decode (FlashInfer at 0.96× and 0.92×) and for prefill (0.95×). The paper shows parity or a small FlashInfer win. Our baseline is stronger because we also include FA3's KV-cache decode kernel and give FA a contiguous padded cache, its best case. FlashInfer always reads a paged cache with shuffled pages.
* **Prefill utilization on uniform/constant** is lower than the paper's (25–34% vs 34–40%). Our H100 sustains only ~744 TFLOP/s in a large GEMM, 75% of the 989 TFLOP/s spec, which explains most of the gap.

## 3. Additional findings

### 3a. Python launch overhead in eager mode (important for experiment 2)
![cudagraph](figures/cudagraph_vs_eager.png)

Kernel time alone hides a large host-side cost in FlashInfer 0.2.0. When decode is called back-to-back in eager PyTorch:
* FlashInfer takes **195–230 µs per call** (CUDA-core) and **245–290 µs** (tensor-core), regardless of problem size.
* FA2 and FA3 take 17–310 µs, which is close to their kernel time.

For GQA decode, where kernels run in 20–70 µs, FlashInfer in eager mode is therefore **3–10× slower** than FA end-to-end. Captured in a **CUDA graph** (`results/cudagraph.csv`), FlashInfer drops to its kernel time (e.g. GQA-4 skewed: 56 µs vs FA2 66 µs vs FA3 72 µs), and the Fig. 8 ranking holds.
**Consequence:** FlashInfer's kernel advantage only shows up in serving engines that use CUDA graphs, as SGLang does for decode. In experiment 2 we must record whether CUDA graphs are enabled for each backend.

### 3b. Page size
![page1](figures/fig8_decode_page1.png)

Switching FlashInfer from 16-token to **1-token pages** (what SGLang uses) costs at most 1.5 percentage points of BW utilization. The one exception is tensor-core MHA decode on skewed batches, which drops from 80% to 75%. This supports the paper's claim (Sec. 3.1) that the block-sparse format with small blocks is efficient. FA2 by contrast needs pages of at least 256 tokens.

### 3c. Scalability sweep (extension of the "limited kernel benchmarks" weakness)
![sweep](figures/sweep_speedup.png)

Batch size ∈ {1, 4, 16, 64, 128}, mean length ∈ {256, 1024, 4096}, 3 seeds. The y-axis is the kernel-time speedup of the best FlashInfer config over the best FA config (`figures/sweep_speedup.csv`).
* **Where FlashInfer wins:** skewed batches of 16–64 requests. Speedups reach **1.5–1.6×** at batch 64 for GQA decode and **1.7×** for prefill with short sequences (mean 256). At batch 128 the gain shrinks again (1.04–1.30× decode), because there are enough requests to fill all SMs even without balancing. Also, from batch 64 upward and at 4096 tokens, some skewed batches need a padded cache too large for 64 GB, so the contiguous FA variants were skipped and only FA2-paged was compared.
* **Where FlashInfer loses:** small batches with short sequences, e.g. batch 1–16 at mean length 256, where FA is 1.1–1.4× faster. These are tiny problems (< 10 µs kernels) where FlashInfer's split-KV + merge path costs more than it saves. Uniform and constant batches stay within ±5% from batch 16 upward.
* **Prefill without skew:** at large batch with mean length ≥ 1024, FA3 beats FlashInfer's FA3-style template by 5–15%.
* **Kernel choice matters:** at batch 128 for GQA-4, FlashInfer's tensor-core decode reaches 69–89% BW while its CUDA-core decode reaches only 59–70%. At batch ≤ 64 the CUDA-core kernel is slightly better. So the backend must pick the right decode kernel for the workload, as SGLang does with its GQA-group-size heuristic.

**Insight for the report** (this is the "when does it stop helping" question in our proposal): FlashInfer's dynamic scheduler pays off when **both** the length CV (skew) **and** the total work are large enough to make imbalance visible (≳ 16 requests, ≳ 16k total tokens). For balanced or very small batches it is neutral or slightly slower than FA3. On H100 a strong FA3 baseline narrows the paper's constant/uniform gains to zero.

## 4. Caveats
* Our H100 is the 64 GB HBM2e variant (half the bandwidth of the paper's SXM5 80 GB). Ratios between kernels are comparable; absolute utilization is not.
* The paper's exact Zipf parameters and page size are not stated, so ours are documented choices. Uniform is exactly 512–1024 as in the paper.
* The "best of" selection gives both libraries their best configuration per batch. Per-kernel numbers are in `figures/summary_main.md` and `figures/all_kernels.png`.
* The sweep uses 3 seeds and 20 iterations; the main experiment uses 10 seeds and 50 iterations.

## 5. Files
* `results/fig8_main.csv`: main experiment, one row per (batch, kernel), including the sequence lengths used
* `results/fig8_page1.csv`: FlashInfer page size 1
* `results/sweep_bs1_4_16_64_128.csv`: scalability sweep. `sweep_partial_oom.csv` is the first attempt, which ran out of memory and is kept only for the record
* `results/cudagraph.csv`: eager vs CUDA-graph per-call latency
* `results/*_gpu.json`: measured GPU peaks
* `figures/paper_comparison.csv`, `figures/summary_main.md`, `figures/summary_page1.md`, `figures/sweep_speedup.csv`

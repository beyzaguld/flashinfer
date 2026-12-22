# Experiment 1: Kernel performance under input dynamism (FlashInfer Sec. 4.2 / Fig. 8)

CS58010 Group 2. Run on MareNostrum 5 (ACC), 22 Nov 2026. Raw data: `results/*.csv`. Figures: `results/figures/`.

## 1. Setup

| | Paper | Ours |
|---|---|---|
| GPU | H100 SXM 80 GB (3.35 TB/s) | **H100 64 GB HBM2e** (MN5 ACC, 700 W, 132 SMs, **1.63 TB/s** theoretical, 1.48 TB/s measured copy BW, 744 TFLOP/s measured fp16 GEMM) |
| Software | CUDA 12.4, PyTorch 2.4.0, FlashInfer v0.2 | CUDA 12.4, PyTorch 2.4.0, FlashInfer 0.2.0.post1 |
| Baseline | FlashAttention main @ c1d146c (FA2 + FA3) | Same commit: FA2 2.6.3 and FA3 (`hopper/`, built from c1d146c) |
| Workload | batch 16; constant 1024, uniform 512–1024, Zipf (mean 1024); fp16, head dim 128 | Same. 32 query heads; MHA (32 KV heads), GQA-4 (8), GQA-8 (4). Uniform: mean length 783, CV ≈ 0.18. Zipf: truncated power law on [16, 16384] with the exponent solved for mean 1024, then rescaled to that mean (CV 1.34–2.82, mean 1.95). 10 random batches each for uniform and skewed; constant length has one batch |
| Metric | BW utilization (decode), FLOPs utilization (causal prefill) | Same. Normalized by **our GPU's** peaks: 1.63 TB/s and 989 TFLOP/s fp16 dense. `*_vs_h100sxm_datasheet.png` uses the paper's 3.35 TB/s instead |

Timing is GPU kernel time from torch.profiler, summed over all kernels of one call (e.g. split-KV + merge). The L2 cache is flushed before each call and the mean is taken over 50 calls. FlashInfer's `plan()` is not timed, because in serving it runs once per batch and is reused by every layer. Decode outputs were checked against an fp32 reference (max abs error 1.2e-3) and prefill outputs against FA2 (max abs difference 3.9e-3).

"FlashInfer" in the plots is the fastest of its two decode kernels (CUDA-core / tensor-core, paged cache with shuffled 16-token pages) or of its prefill templates (FA2-style / FA3-style, each with contiguous and paged K/V). "FlashAttention" is the fastest of FA2 (contiguous cache), FA2 (paged, page 256, decode only) and FA3 (contiguous cache). FA3 at this commit has no paged-KV support. The best variant is picked per batch for both libraries.

## 2. Main result (Fig. 8 reproduction)

![decode](figures/fig8_decode.png)
![prefill](figures/fig8_prefill.png)

Utilization in %, mean over batches (our GPU's peaks; paper numbers are relative to H100 SXM):

| Kernel | Heads | Dist | Ours FI | Ours FA | **Ours FI/FA (kernel-time speedup)** | Paper FI | Paper FA | Paper FI/FA |
|---|---|---|---|---|---|---|---|---|
| decode | MHA | constant | 86.0 | 85.9 | 1.00 | 73 | 70 | 1.04 |
| decode | MHA | uniform | 81.4 | 82.0 | 0.99 | 65 | 58 | 1.12 |
| decode | MHA | skewed | 82.6 | 75.8 | **1.09** (1.06–1.16) | 73 | 53 | 1.38 |
| decode | GQA-4 | constant | 63.7 | 66.3 | 0.96 | 43 | 43 | 1.00 |
| decode | GQA-4 | uniform | 59.3 | 58.7 | 1.01 | 43 | 36 | 1.19 |
| decode | GQA-4 | skewed | 63.0 | 47.7 | **1.35** (1.17–1.70) | 52 | 35 | 1.49 |
| decode | GQA-8 | constant | 53.8 | 58.5 | 0.92 | 32 | 32 | 1.00 |
| decode | GQA-8 | uniform | 49.5 | 49.9 | 0.99 | 29 | 28 | 1.04 |
| decode | GQA-8 | skewed | 52.4 | 39.0 | **1.36** (1.22–1.62) | 39 | 29 | 1.34 |
| prefill | MHA | constant | 31.9 | 33.6 | 0.95 | 40 | 37 | 1.08 |
| prefill | MHA | uniform | 25.2 | 25.4 | 1.00 | 39 | 34 | 1.15 |
| prefill | MHA | skewed | 54.5 | 45.8 | **1.19** (1.16–1.23) | 48 | 44 | 1.09 |

(Our speedup column is the mean of per-batch speedups, with min–max over the 10 batches in brackets. The paper prints only rounded bar labels, so its ratios are computed from those labels.)

**What reproduces**
* **Skewed lengths:** FlashInfer is faster on every skewed batch. GQA-8 matches the paper's ratio (1.36 vs 1.34), GQA-4 is somewhat lower (1.35 vs 1.49), MHA decode is clearly lower (1.09 vs 1.38) and prefill is higher (1.19 vs 1.09).
* **Gain grows with imbalance for GQA decode:** over the 10 skewed batches the speedup correlates with the CV of the lengths (r = 0.85 for GQA-4 and for GQA-8). This supports the paper's load-balancing explanation. MHA decode (r = 0.29) and prefill (r = -0.43) do not show this trend.
* **Ranking against each FA version separately:** against the best FA2 variant, FlashInfer wins skewed decode by 1.25–1.36×, and its FA2-style prefill template beats FA2 by 1.12–1.32×. Against FA3 it wins on skewed batches (decode 1.11–1.94×, prefill 1.19×).

**What does not reproduce**
* **Uniform (512–1024):** we see no gain (0.99–1.01×), while the paper reports 1.04–1.19×. FA3 does not explain this for decode, because FA2 alone already matches FlashInfer (0.99–1.01×). We did not isolate the cause.
* **Constant lengths:** FA3 is faster than FlashInfer for GQA decode (FlashInfer at 0.96× and 0.92×) and for prefill (0.95×). The paper shows parity or a small FlashInfer win. For GQA decode the difference comes from FA3's KV-cache kernel: against FA2 alone FlashInfer is at 1.00–1.01×.
* **MHA decode on skewed lengths:** the paper's 1.38× is out of reach on our GPU. FA already reaches 76% of peak BW, and the best kernel in any of our runs reaches 96% (1.57 TB/s, Sec. 3c), so at most 1.27× was available. FlashInfer's MHA utilization is higher than in the paper (81–86% vs 65–73%).
* **Prefill utilization** is lower than the paper's on uniform and constant batches (25–34% vs 34–40%) but higher on skewed ones (46–54% vs 44–48%). A slower GPU alone therefore does not explain the gap. The paper does not state how it counts FLOPs; we count only the causal triangle.
* **Paged prefill:** with FlashInfer's paged cache, as used in serving, the prefill gain on skewed batches drops from 1.19× to 1.04× (1.02–1.09). Constant and uniform batches are at 0.93× and 0.98×.

## 3. Additional findings

### 3a. Python launch overhead in eager mode
![cudagraph](figures/cudagraph_vs_eager.png)

Kernel time alone hides a large host-side cost in FlashInfer 0.2.0. When decode is called back-to-back in eager PyTorch (3 batches, 1 for constant; only `run()` is timed, `plan()` runs once beforehand):
* FlashInfer takes **195–230 µs per call** (CUDA-core) and **245–290 µs** (tensor-core), even when the kernel itself takes under 60 µs.
* FA2 and FA3 take 17–310 µs, within about 5 µs of their CUDA-graph time.

For GQA decode, where kernels run in 15–72 µs, FlashInfer in eager mode is therefore **3–13× slower** than FA (GQA-4 2.8–5.0×, GQA-8 4.5–12.6×). Replayed from a **CUDA graph** (`results/cudagraph.csv`), the host cost disappears (e.g. GQA-4 skewed: 56 µs vs FA2 66 µs vs FA3 72 µs), and FlashInfer is again fastest on skewed batches. On constant and uniform GQA batches it is at 0.89–0.98×. The L2 cache is not flushed here, so these times are below those of Sec. 2.
**Consequence:** in eager mode FlashInfer's advantage disappears when the GPU kernel is shorter than the launch cost of roughly 200 µs, which holds for all GQA decode batches here. Long kernels keep it: eager skewed prefill is still 1.12× faster than FA3. SGLang uses CUDA graphs for decode, and Experiment 2 includes a run with them disabled.

### 3b. Page size
![page1](figures/fig8_decode_page1.png)

Switching FlashInfer from 16-token to **1-token pages** (what SGLang uses) costs at most 1.3 percentage points of mean BW utilization. The one exception is tensor-core MHA decode on skewed batches, which drops from 80% to 75%. This supports the paper's claim (Sec. 3.1) that the block-sparse format with small blocks is efficient. FA2 by contrast needs a page size that is a multiple of 256 tokens.

### 3c. Scalability sweep (extension of the "limited kernel benchmarks" weakness)
![sweep](figures/sweep_speedup.png)

Batch size ∈ {1, 4, 16, 64, 128}, mean length ∈ {256, 1024, 4096}, 3 batches each (1 for constant). Prefill at batch 128 and length 4096 was not run. The y-axis is the kernel-time speedup of the best FlashInfer config over the best FA config (`results/figures/sweep_speedup.csv`).
* **Missing baselines:** contiguous FA2 and FA3 were skipped when the padded cache exceeded the benchmark's 12 GB limit. 18 of 315 decode batches (skewed, batch ≥ 64, mean length ≥ 1024) therefore compare only with FA2-paged, which inflates the gain. The figure includes them; the ranges below use only settings with all baselines.
* **Where FlashInfer wins:** skewed batches of 16 or more requests. For decode the gain peaks at batch 64 (GQA-8 **1.53–1.61×**, GQA-4 **1.29–1.41×**) and falls to 1.04–1.25× at batch 128, probably because more requests fill the SMs even without balancing. Prefill reaches **1.70×** at batch 64 with mean length 256 and stays at 1.25–1.63× at batch 128.
* **Where FlashInfer loses:** short sequences (mean length 256). FA decodes 1.15–1.30× faster at batch 1 and 1.06–1.41× faster for constant and uniform GQA batches of 4–16. These GQA kernels take only 9–23 µs. On skewed batches of 4–16 the disadvantage largely disappears (0.96–1.20×), and in prefill FlashInfer is 1.07–1.15× faster at batch 4. Constant and uniform decode with mean length ≥ 1024 stays at 0.92–1.01× at batch 16 and 0.96–1.01× from batch 64 upward.
* **Prefill without skew:** at batch 64–128 with mean length ≥ 1024, FA3 is 1.04–1.16× faster than the best FlashInfer variant and 1.08–1.79× faster than FlashInfer's own FA3-style template.
* **Kernel choice matters:** on skewed GQA-4 batches the tensor-core kernel is 1.7–2.0× faster at batch 128, where the CUDA-core kernel drops to 39–42% of peak BW (tensor-core 67–84%). At batch 64 the tensor-core kernel is the slower one, with 17–18% lower BW utilization. On constant and uniform GQA-4 batches of 64–128 the two are within 5%. So the right kernel depends on batch size and skew. SGLang looks only at the group size: 0.3.4 uses CUDA cores for sizes 1, 2, 4 and 8, and 0.4.3 uses tensor cores only above 4, so both decode GQA-4 on CUDA cores.

**Summary:** FlashInfer's dynamic scheduler pays off when the lengths are skewed **and** the batch is large enough to make imbalance visible. At batch 16, skewed GQA decode gains 1.20–1.27×, except GQA-8 at mean length 256 (0.99×). On balanced batches it is neutral or slightly slower than FA, and for small batches of short sequences FA is up to 1.4× faster.

## 4. Caveats
* Our H100 is the 64 GB HBM2e variant (half the bandwidth of the paper's SXM5 80 GB). Absolute utilization is not comparable, and ratios between kernels transfer only partly (Sec. 2).
* The paper also reports an A100; we reproduce only the H100 panels of Fig. 8.
* The paper's exact Zipf parameters and page size are not stated, so ours are documented choices. Uniform is exactly 512–1024 as in the paper.
* The "best of" selection gives both libraries their best configuration per batch. Per-kernel numbers are in `results/figures/summary_main.md` and `results/figures/all_kernels.png`.
* The sweep uses 3 seeds and 20 iterations; the main experiment uses 10 seeds and 50 iterations. Constant length always uses one batch, so its rows are single measurements.

## 5. Files
* `results/fig8_main.csv`: main experiment, one row per (batch, kernel), including the sequence lengths used
* `results/fig8_page1.csv`: FlashInfer page size 1
* `results/sweep_bs1_4_16_64_128.csv`: scalability sweep. `results/sweep_partial_oom.csv` is an incomplete run that stopped with an out-of-memory error; it is not used in the analysis
* `results/cudagraph.csv`: eager vs CUDA-graph per-call latency
* `results/*_gpu.json`: measured GPU peaks
* `results/figures/paper_comparison.csv`, `results/figures/summary_main.md`, `results/figures/summary_page1.md`, `results/figures/sweep_speedup.csv`: derived tables

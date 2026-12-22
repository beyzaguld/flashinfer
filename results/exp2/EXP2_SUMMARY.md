# Experiment 2: End-to-end LLM serving (FlashInfer paper Sec. 4.1 / Fig. 7)

CS58010 Group 2. Runs on MareNostrum 5 ACC, 10-11 Dec 2026. All serving and decode-step numbers below come from files in `results/exp2/`
(cluster: `/gpfs/projects/etur76/flashinfer-repro/results/exp2/`, which also holds the raw outputs in `raw/`).

## 1. Goal

Reproduce Fig. 7 for **Llama 3.1 8B Instruct on 1 GPU**: median inter-token latency (ITL) and median time-to-first-token (TTFT) of
SGLang v0.3.4 with the FlashInfer attention backend vs. the Triton attention backend, on ShareGPT and on a synthetic "Variable"
workload (512-2048 token prompts). The paper sets the request rate so that P99 TTFT < 200 ms.

Paper values (Fig. 7, 8B, 1x H100 SXM). From the extracted figure text, the first two numbers are Triton and the next two FlashInfer, matching the legend order:

| | ITL Triton | ITL FlashInfer | TTFT Triton | TTFT FlashInfer |
|---|---|---|---|---|
| ShareGPT | 21.7 | 13.5 (1.61x) | 49.2 | 38.8 (1.27x) |
| Variable | 29.6 | 9.1 (3.25x) | 61.8 | 53.2 (1.16x) |

## 2. Setup

| | Paper | Ours |
|---|---|---|
| GPU | H100 SXM 80 GB, 3.35 TB/s | **H100 64 GB HBM2e, 1.63 TB/s** (1.48 TB/s measured in Exp1), 700 W, 132 SMs |
| Serving engine | SGLang v0.3.4 | **SGLang 0.3.4** (exact), vllm 0.5.5 (pinned by sglang), transformers 4.45.2 |
| FlashInfer | "v0.2" | **0.2.0.post1** AOT wheel (cu124/torch2.4), plus a one-function compatibility patch (below). Extra config: **0.1.6**, which SGLang 0.3.4 shipped with |
| Triton / PyTorch / CUDA | Triton 3.0, PyTorch 2.4.0, CUDA 12.4 | triton 3.0.0, torch 2.4.0+cu124, CUDA 12.4 (exact) |
| Model | Llama 3.1 8B Instruct, fp16 | `unsloth/Meta-Llama-3.1-8B-Instruct` (ungated mirror, sha256 matches the HF LFS ids), `--dtype float16` |
| ShareGPT | ShareGPT_V3_unfiltered_cleaned_split.json | same file (672,837,942 B). bench_serving's ShareGPT sampler: prompt ≤ 1024 and prompt+output ≤ 2048 tokens. Mean prompt 224 tokens, mean output 191 tokens (real ShareGPT reply lengths) |
| Variable | prompt lengths uniform in 512-2048 | `--dataset-name random --random-input-len 2048 --random-range-ratio 0.25`: input uniform in [512, 2048] (mean 1316), **output uniform in [64, 256]** (mean 163, our choice; the paper gives none for Fig. 7) |
| Arrivals / metric | P99 TTFT < 200 ms | Poisson arrivals, greedy decoding, `ignore_eos`. Request-rate sweep with N = clamp(100·rate, 300, 1200–2000) prompts per run. **3 repetitions** (seeds 1, 2, 3, the same for both backends) |

**Environments** (built offline, wheels in `$ROOT/wheels_sglang`, sha256 verified):
* `env/sglang`: sglang 0.3.4 + flashinfer 0.2.0.post1. SGLang 0.3.4 imports `flashinfer.decode._grouped_size_compiled_for_decode_kernels`, which 0.2 removed. We re-define it with the 0.1.6 semantics (`exp2/scripts/patch_sglang034_fi02.py`). With group size 4 this means Llama-8B decode uses the CUDA-core kernel, as in unpatched SGLang 0.3.4. All other calls SGLang 0.3.4 makes (`begin_forward`, `forward`, `forward_return_lse`, `data_type=`, 3-D (k,v) tuples, sampling API) still exist in 0.2.0.post1 as deprecated aliases. A smoke test with two short prompts (48 greedy tokens each) gave identical text for Triton and FlashInfer 0.2 (`results/exp2/smoke/`). Output correctness with the radix cache on is discussed in Sec. 4.5. A second, optional patch (`patch_sglang034_prefill_backend.py`) lets an environment variable choose the paged-prefill backend. It is used only in the `ctx4096pfa2` run.
* `env/sglang_fi016`: the same, but with flashinfer 0.1.6 (no patch needed).
* Two cluster fixes were needed: `LD_LIBRARY_PATH` must include `/apps/ACC/SQLITE3` (the system sqlite is too old for `outlines`→`diskcache`), and a stub `pyairports` package (PyPI now only has an empty placeholder).

**Server configuration**, identical for both backends: SGLang defaults (mem_fraction 0.88, chunked prefill 8192, lpm schedule, CUDA graphs for decode batch ≤ 160, max 2049 running requests), plus `--dtype float16`. Client and server run in the same Slurm job on the same node (one H100 each).
**Main configuration = `--disable-radix-cache`** (variant `noradix`). The reason is the FlashInfer-0.2 crash in Sec. 4.5. The radix-cache hit rate in these workloads is only 1-2% of the prompt tokens (shared BOS/template tokens), and the radix-on runs (`default`) give the same numbers (Sec. 4.1).

Variants (raw directory names are `<env>__<backend>__<dataset>__<variant>`):

| variant | what | reps |
|---|---|---|
| `noradix` | **main**, paper-like: default context length (131072), radix cache off | 3 |
| `default` | SGLang defaults (radix cache on) | 3 (FlashInfer: 1-4, crashed runs excluded) |
| `ctx4096` | `--context-length 4096` for both backends, radix cache on. All requests are ≤ 2304 tokens, so this changes no request. It removes a Triton CUDA-graph artifact (Sec. 4.2) | 3 (FlashInfer on Variable: 2 at 2, 4, 8 and 12 req/s, crashed runs excluded) |
| `nocudagraph` | `--disable-cuda-graph` ablation (radix on) at 2/4/8 req/s (ShareGPT) and 2/4 req/s (Variable) | 2 |
| `sglang_fi016 default` | FlashInfer 0.1.6 instead of 0.2.0.post1, radix cache on | 2 |
| `ctx4096pfa2` | `ctx4096` with FlashInfer paged prefill forced to the FA2 template, ShareGPT only (crash diagnosis) | 3 |

We also ran a static-batch decode-step benchmark through SGLang's own ModelRunner, with CUDA graphs on and off (`exp2/bench/bench_decode_step.py`).

## 3. Main result (Fig. 7 reproduction)

![fig7](figures/fig7_repro_noradix.png)

`figures/fig7_repro_noradix.png`. Hatched bars are the paper, solid bars are ours, both at several fixed request rates and at the paper's selection rule (data in `exp2_summary_table.csv`, mean of 3 reps).

**Median ITL / median TTFT in ms (main config `noradix`):**

| ShareGPT | Triton ITL | FI ITL | ITL speedup | Triton TTFT | FI TTFT | TTFT speedup |
|---|---|---|---|---|---|---|
| paper (P99 TTFT < 200 ms) | 21.7 | 13.5 | 1.61x | 49.2 | 38.8 | 1.27x |
| ours 4 req/s | 17.8 | 12.9 | 1.38x | 28.4 | 32.0 | 0.89x |
| ours 8 req/s | 33.9 | 13.3 | 2.54x | 35.0 | 32.1 | 1.09x |
| ours 12 req/s | 66.0 | 14.4 | 4.58x | 43.9 | 33.3 | 1.32x |
| ours, rule "highest rate with P99 TTFT < 200 ms" | 39.8 @32 req/s | 28.9 @28 req/s | 1.38x | 35.4 | 38.5 | 0.92x |

| Variable | Triton ITL | FI ITL | ITL speedup | Triton TTFT | FI TTFT | TTFT speedup |
|---|---|---|---|---|---|---|
| paper (P99 TTFT < 200 ms) | 29.6 | 9.1 | 3.25x | 61.8 | 53.2 | 1.16x |
| ours 2 req/s | 15.5 | 12.8 | 1.21x | 53.8 | 52.0 | 1.03x |
| ours 4 req/s | 22.1 | 13.9 | 1.59x | 58.2 | 54.5 | 1.07x |
| ours 6 req/s | 32.2 | 15.0 | 2.15x | 67.4 | 57.1 | 1.18x |
| ours, rule "highest rate with P99 TTFT < 200 ms" | 32.2 @6 req/s | 20.5 @10 req/s | 1.57x | 67.4 | 64.7 | 1.04x |

Every row is the mean of 3 seeds. The standard deviation in these tables is at most 3.8 ms for ITL (Triton, ShareGPT 8 req/s) and 2.6 ms for TTFT (Triton, Variable 2 req/s). It is largest for Triton near its load limit. At the points selected by the rule it is ≤ 1.7 ms for ITL and ≤ 1.2 ms for TTFT (`exp2_operating_points.csv`). Full curves are in `figures/curves_sglang_noradix.png`. FlashInfer vs. Triton at every common rate is in `exp2_same_rate.csv`.

**What reproduces:** with SGLang 0.3.4, SGLang's FlashInfer backend gives lower ITL than its Triton backend on both workloads, at every common request rate. With the paper's rule we measure 1.38x on ShareGPT and 1.57x on Variable (paper: 1.61x and 3.25x). So the direction of the ITL result reproduces. Its size is set by the request rate, which the paper omits for Fig. 7:

| ITL speedup FlashInfer vs Triton, main config | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 | 24 | 28 | 32 req/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ShareGPT | 1.06x | 1.16x | 1.38x | 1.78x | 2.54x | 3.88x | 4.58x | 4.33x | 3.25x | 1.86x | 1.39x | 1.08x | 1.16x |
| Variable | 1.09x | 1.21x | 1.59x | 2.15x | 4.36x | 4.05x | 2.46x | 1.55x | 1.12x | – | – | – | – |

**What does not reproduce:**
* **TTFT on ShareGPT.** At 1-4 req/s, FlashInfer 0.2's TTFT is 4-6 ms *higher* than Triton's (32.0 vs 28.4 ms at 4 req/s). FlashInfer wins TTFT only at 8-16 req/s, where Triton's slow graph-mode decode steps delay the prefills. The two are equal at 20 req/s, and FlashInfer is slower again at ≥ 24 req/s. On Variable (long prompts) FlashInfer's TTFT is 3-15% lower at 2-6 req/s (1.03-1.18x, paper 1.16x), but this advantage mostly disappears once the Triton artifact is removed (1.00-1.02x, Sec. 4.2).
* **Absolute values.** Our GPU has half the bandwidth, so our ITL floor at batch 1 is 11.7 ms. The paper's 9.1 ms is below what our GPU can reach (Sec. 4.4).
* **The SLO rule.** SGLang always schedules prefill first, so on ShareGPT P99 TTFT stays below 200 ms up to 28 req/s with FlashInfer (204 ms at 32) and up to 32 req/s with Triton (180 ms, the highest rate tested). About 190 requests then run at once on average (output tokens/s × median TPOT). Batches above 160 decode without CUDA graphs, and ITL is 29-40 ms. The rule also selects different rates for the two backends: at an equal 28 req/s the ITL ratio is 1.08x, not 1.38x. We therefore report fixed-rate comparisons alongside it. On Variable, Triton exceeds the limit above 6 req/s and FlashInfer above 10 req/s. With the artifact removed both backends reach 10 req/s.
* **Most important:** the ITL gap to Triton in SGLang 0.3.4 is **not** caused by attention-kernel quality. It is a CUDA-graph artifact of SGLang's Triton backend (Sec. 4.2).

## 4. Analysis

### 4.1 Radix cache does not matter for performance
At the same rates, `default` (radix on) and `noradix` agree within run-to-run noise as long as the server is not saturated (Variable up to 12 req/s). Examples: ShareGPT 8 req/s ITL Triton 33.8 / 33.9 ms, FI 13.3 / 13.3 ms. Variable 4 req/s ITL Triton 21.9 / 22.1, FI 13.8 / 13.9 (`exp2_same_rate.csv`). Switching the main config to `noradix` therefore changes no conclusion.

### 4.2 Why Triton is slow: decode kernel grid sized to the 128K context under CUDA graphs
![decode](figures/decode_step_static.png)

Static decode-step latency (ms, input 1024 tokens; `exp2_decode_step_static.csv`):

| batch | 1 | 16 | 32 | 64 | 128 | 160 |
|---|---|---|---|---|---|---|
| FlashInfer 0.2, CUDA graph | 11.71 | 13.52 | 14.92 | 18.28 | 24.83 | 29.43 |
| FlashInfer 0.2, eager | 16.78 | 17.20 | 17.49 | 19.31 | 25.69 | 30.42 |
| Triton, CUDA graph, ctx 131072 (default) | 11.99 | 18.32 | 24.62 | 38.07 | **65.29** | – |
| Triton, eager, ctx 131072 | 12.94 | 14.47 | 15.74 | 19.29 | 26.43 | – |
| Triton, CUDA graph, ctx 4096 | 11.77 | 13.46 | 14.92 | 18.67 | 26.37 | – |

In SGLang 0.3.4, `triton_backend.py` sets `cuda_graph_max_seq_len = model_config.context_len` (131072 for Llama 3.1). The captured decode kernel then launches `cdiv(131072, 64) = 2048` KV blocks per (request, head group), almost all of which exit immediately. The extra step cost grows linearly with batch size and does not depend on the real sequence lengths: at batch 128 it is 39.1 ms with 512-token inputs and 38.9 ms with 1024-token inputs (default minus 4096 context), i.e. 0.30 ms per request and step. With `--context-length 4096`, Triton in graph mode is within 1% of FlashInfer up to batch 32, 2% slower at batch 64 and 6% slower at batch 128. Triton without CUDA graphs is also 6% slower than graph-mode FlashInfer at batch 128. This explains four observations:
1. Triton gets *faster* when CUDA graphs are disabled: ShareGPT 8 req/s ITL 14.5 ms without vs 33.9 ms with graphs (`nocudagraph`).
2. The gap grows with load. Slow steps keep requests in the server longer, which makes the batch larger and the steps slower still. At 12 req/s on ShareGPT, Triton holds about 123 running requests and FlashInfer about 40 (output tokens/s × median TPOT).
3. Triton's ITL curve is non-monotonic (peak 66 ms at 12-14 req/s, then 31-40 ms at 20-32 req/s). Above 160 running requests SGLang leaves the CUDA graph and runs eager, which removes the artifact.
4. The paper used SGLang 0.3.4 and Llama 3.1, whose default context length is 131072, so its Triton numbers very likely contain this artifact too. The paper does not publish its server flags, so this cannot be confirmed. With Llama 3 (8K context) the kernel would launch 16 times fewer blocks.

**Fair comparison (`ctx4096`, artifact removed, all other settings equal, ms):**

| | ShareGPT 4 | 8 | 12 | 20 | 24 req/s | Variable 2 | 4 | 6 | 8 | 10 | 12 req/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seeds | 3 | 3 | 3 | 3 | 3 | 2 | 2 | 3 | 2 | 3 | 2 |
| ITL Triton | 12.65 | 13.29 | 14.33 | 18.69 | 21.34 | 13.12 | 14.20 | 15.16 | 16.73 | 21.18 | 27.23 |
| ITL FlashInfer | 12.93 | 13.34 | 14.38 | 19.75 | 23.79 | 12.75 | 13.83 | 14.91 | 16.54 | 20.45 | 25.91 |
| ITL speedup FI | 0.98x | 1.00x | 1.00x | 0.95x | 0.90x | 1.03x | 1.03x | 1.02x | 1.01x | 1.04x | 1.05x |
| TTFT Triton | 26.3 | 26.4 | 26.9 | 28.9 | 30.1 | 52.4 | 56.6 | 58.4 | 61.3 | 66.9 | 72.7 |
| TTFT FlashInfer | 31.9 | 32.3 | 33.2 | 35.6 | 36.7 | 52.6 | 55.4 | 57.5 | 59.6 | 65.5 | 70.4 |

Only seeds that are valid for both backends are averaged. `exp2_same_rate.csv` averages all valid runs, so its Variable values differ slightly (1.08x at 12 req/s, from 3 Triton seeds and 2 FlashInfer seeds). These runs keep the radix cache on, which does not change timing (Sec. 4.1). 6 of the 8 FlashInfer servers in this setting crashed (Sec. 4.5).

With the artifact removed, FlashInfer and Triton are **close to parity**. On Variable (longer, more variable KV lengths) FlashInfer gains 1-5% in ITL, with the lower ITL in all 14 seed pairs, and up to 3% in TTFT. The SLO rule gives 10 req/s for both. On ShareGPT FlashInfer's ITL is equal at 8-12 req/s and 6-11% higher at 20-24 req/s, and its TTFT is 5.5-6.7 ms higher at 4-24 req/s. We did not isolate the cause of the higher ITL at 20-24 req/s. It is not the eager step itself, because the static eager steps at batch 160 are equal (30.4 ms FlashInfer, 30.2 ms Triton with 4096 context). The result agrees with Exp1: FlashInfer's kernel advantage appears for skewed or long-KV batches and is small for short, balanced ones.

### 4.3 FlashInfer 0.2 host overhead (link to Exp1) and FlashInfer 0.1.6 vs 0.2
* **Eager decode:** FlashInfer 0.2 costs +5.1 ms per decode step at batch 1 without CUDA graphs (16.78 vs 11.71 ms). That is ~160 µs per layer over 32 layers, somewhat below the 195-230 µs per call measured in isolation in Exp1. FlashInfer 0.1.6 eager costs only +0.6 ms (12.30 vs 11.68 ms, `exp2_decode_step_fi016_vs_fi02.csv`). The gap between the two versions shrinks with batch size and is 0.2-0.4 ms at batch 64-160. With CUDA graphs both versions are identical (≤ 0.05 ms difference).
* **Serving (ablation `nocudagraph`):** without CUDA graphs FlashInfer ITL rises from 13.3 to 18.4 ms (ShareGPT 8 req/s) and from 13.8 to 18.0 ms (Variable 4 req/s), and is then higher than Triton's (14.5 and 15.4 ms). Its ITL advantage in the default configuration therefore depends on CUDA graphs.
* **TTFT:** prefill is never graphed in SGLang, so the host overhead also shows up in TTFT on short ShareGPT prompts. On the same seeds, FlashInfer 0.2 is 4.6-6.5 ms slower than FlashInfer 0.1.6 at 1-24 req/s (30.5-36.6 vs 25.7-30.2 ms). A single 512-token prefill takes 20.7-21.8 ms with 0.2, 19.3-19.6 ms with 0.1.6 and 18.2-18.5 ms with Triton. At 1024 tokens all three take about 30 ms. The FastRun launch path (`improve_adaptive/`) targets this overhead at kernel level. It was not measured in this serving setup.
* **ShareGPT at high load:** FlashInfer 0.2's ITL is also worse than 0.1.6's (24 req/s: 23.5 vs 20.8 ms, 32 req/s: 34.8 vs 29.3 ms, same seeds).
* **Variable (long prompts, compute-bound prefill):** the versions are equal within noise. At 1-14 req/s the TTFT difference is at most 1.2 ms in either direction, and 0.1.6's ITL is 0.1-0.5 ms lower.
* In SGLang 0.3.4 we therefore measured no benefit of FlashInfer 0.2 over 0.1.6 (`curves_sglang_fi016_default.png`).

### 4.4 Effect of our GPU's lower bandwidth (1.63 vs 3.35 TB/s)
* Decode of an 8B model at small batch is bound by reading the weights. A decode step reads about 15.0 GB of fp16 weights (16.1 GB in total minus the 1.05 GB embedding table, which is only a lookup). At our measured 1.48 TB/s this takes at least 10.1 ms. We measure 11.7 ms per step at batch 1, about 87% of the achievable bandwidth. The paper's 9.1 ms is therefore below what our GPU can reach. On H100 SXM (3.35 TB/s) the same floor is about 4.5 ms at the specified bandwidth.
* KV cache per token for Llama-3.1-8B is 32 layers × 8 KV heads × 128 × 2 (K,V) × 2 B = 128 KiB. At batch 32 with 1K-token contexts that is 4.3 GB per step against 15.0 GB of weights, so attention is about 22% of a decode step. The share is 36% at batch 64 and 53% at batch 128. The measured step times agree: the part above the batch-1 step is 21.5%, 35.9% and 52.8% of the FlashInfer graph-mode step.
* Against a baseline that already runs near memory bandwidth, even a free attention kernel would give at most about 1.3x at batch 32. A 3.25x ITL gap (paper, Variable) therefore indicates a slow baseline rather than a fast FlashInfer kernel, which is consistent with the Triton artifact in 4.2.
* The half bandwidth makes everything memory-bound slower by up to ~2x, but it affects both backends equally. Ratios at the same batch size are comparable, absolute ms and request rates are not. At a fixed request rate our GPU also runs larger batches than an H100 SXM, by up to about 2x.

### 4.5 Stability: FlashInfer 0.2.0.post1 + SGLang 0.3.4 crashes with the radix cache on
**Crash counts.** With the radix cache on, 15 of 23 FlashInfer 0.2 servers died with `CUDA error: an illegal memory access`, about one crash per 6,800 prefills (`exp2_server_crashes.csv`):

| server | servers | crashed | prefill batches |
|---|---|---|---|
| FlashInfer 0.2, radix on: `default` | 13 | 9 | 63,668 |
| FlashInfer 0.2, radix on: `ctx4096` | 8 | 6 | 33,485 |
| FlashInfer 0.2, radix on: `nocudagraph` | 2 | 0 | 4,339 |
| FlashInfer 0.2, radix on, FA2 template forced for the paged prefill (`ctx4096pfa2`) | 1 | 0 | 19,418 |
| FlashInfer 0.2, radix on, `CUDA_LAUNCH_BLOCKING=1` (`debug`) | 1 | 0 | 1,202 |
| FlashInfer 0.2, radix off (`noradix`) | 8 | 0 | 66,584 |
| FlashInfer 0.1.6, radix on | 4 | 0 | 41,793 |
| Triton, all variants | 13 | 0 | 135,003 |

* The 13 runs with failed requests are flagged `valid=False` in `exp2_runs.csv` and excluded from all averages. The server of job 49976479 (Variable, `default`) crashed at 3 req/s after 175 of 300 requests. None of its runs are in `exp2_runs.csv`.
* The controls point to the FA3-template (sm90) paged prefill of 0.2.0.post1 under SGLang 0.3.4's call pattern. The FA2 control is small: at the ShareGPT crash rate (5 crashes in 65,930 prefills) about 1.5 crashes would be expected in its 19,418 prefills. The `CUDA_LAUNCH_BLOCKING=1` control (3 runs on one server) is too short to say anything about a race.
* Nearly every prefill in a radix-on server has a short cache hit, because all prompts share their first tokens. A short hit just before a crash is therefore no evidence about the cause.

**Zero-length rows.** FlashInfer 0.2.0.post1's FA3 template also returns wrong results for a row that has no KV tokens. `exp2/bench/zero_length_rows.py` is a standalone reproducer that compares the FA3 and FA2 templates without a server. The correct output of such a row is zero. With KV lengths `0,700` and `3,0,900,6` and seeds 1 and 2, the FA3 template returned non-zero output in 150 of 150 iterations and the FA2 template in 0. Without such a row both templates agree within 3.9e-3.

```bash
python exp2/bench/zero_length_rows.py --kv-lengths 3,0,900,6 --iterations 150 --seed 1
```

SGLang 0.3.4 creates such rows when a prefill batch of at least 4,096 tokens mixes requests with and without a cached prefix. We tested this case on a modified SGLang 0.3.4 build, not on the servers of the runs above. Each row of `exp2_zero_length_servers.csv` is one fresh server that received 120 requests of about 5,000 tokens, half of them sharing a 4-token prefix:

| template | workaround | servers | crashed | prefills | outputs that differ from the FA2 run with the same seed |
|---|---|---|---|---|---|
| FA3 | none | 10 | 6 | 718 | 62 of 240 (26%), 2 servers |
| FA3 | `zero_length_fix`: empty rows replaced by a masked one-token row | 10 | 0 | 1,032 | 15 of 720 (2%), 6 servers |
| FA3 | `index_padding`: page-index array padded by 128 entries | 6 | 0 | 611 | 156 of 720 (22%), 6 servers |
| FA2 | none | 6 | 0 | 611 | reference |

* Padding the index array stops the crashes but not the wrong text. Replacing the empty rows stops both, up to a 2% difference. There is no FA2-against-FA2 repeat, so we cannot say how much of the 2% is numerical noise.
* **Zero-length rows do not explain the 15 crashes in the first table.** The last logged prefill before each of them had fewer than 4,096 tokens in total. SGLang 0.3.4 then passes the full sequence lengths to the paged kernel, so these batches had no zero-length rows. Their exact cause stays open.
* A unit test of the paged prefill with short prefixes (`exp2/bench/fi02_paged_prefill_test.py`, FA2 and FA3, page size 1, prefixes of 1-8 tokens, under compute-sanitizer and with poisoned index buffers) is clean and numerically correct (max error 2e-3). It contains no zero-length rows and did not reproduce the original crashes.

## 5. Limitations and deviations from the paper
* The GPU has half the memory bandwidth and less memory (64 GB). Absolute latencies and request rates are not comparable; ratios at the same batch size are.
* We used FlashInfer **0.2.0.post1** (release wheel) with a one-function compatibility shim, while the paper only states "v0.2". A newer SGLang was not needed because 0.3.4 runs with 0.2.0.post1. With the radix cache on, this combination crashes and can return wrong text (4.5).
* The main config disables the radix cache. Radix-on numbers are equal within noise below saturation (4.1). The `ctx4096` and FlashInfer 0.1.6 runs keep the radix cache on.
* Choices the paper does not specify for Fig. 7: Variable output lengths (uniform 64-256; its App. G.3 fixes them at 256), number of prompts, Poisson arrivals, greedy decoding, `ignore_eos`.
* On ShareGPT the paper's SLO rule selects very high-load operating points on our hardware, with different rates for the two backends, so fixed-rate comparisons are given too.
* Nodes are shared (one GPU per job, other jobs on the other GPUs). The main configuration has 3 seeds, the ablations 2-3. In the main configuration the ITL standard deviation is ≤ 0.3 ms for FlashInfer up to 16 req/s on ShareGPT and 8 req/s on Variable, but reaches 7.9 ms for Triton near its load limit (`exp2_by_rate.csv`).
* The server-log "decode step vs batch" plots (`decode_step_vs_batch_*.png`) are approximate: SGLang logs throughput averaged over 40 steps, including prefills. The static benchmark in 4.2 is the exact measurement.
* The paper's 70B experiment on 4x H100 was not reproduced.

## 6. Files
* Code (local `exp2/`, cluster `$ROOT/exp2/`):
  * `scripts/setup_sglang.sbatch`, `sglang_req.in/.lock`, `sglang_wheel_urls.txt`, `sglang_wheels.sha256`, `patch_sglang034_fi02.py`, `patch_sglang034_prefill_backend.py`, `env_sglang.sh`: offline environment
  * `scripts/run_exp2.sbatch`: one job = server + client sweep. Env vars `VENV, BACKEND, DATASET, RATES, REPS, REP_START, EXTRA_SERVER_ARGS, TAG`
  * `scripts/submit_main.sh`, `smoke_sglang.sbatch`, `verify_model.sbatch`, `bench_decode_step.sbatch`, `fi02_test.sbatch`, `analyze.sbatch`
  * `bench/bench_decode_step.py`, `bench/fi02_paged_prefill_test.py`
  * `bench/zero_length_rows.py`: standalone reproducer for the zero-length-row bug of the FA3 template (Sec. 4.5)
  * `analysis/exp2_analyze.py`, `analysis/exp2_fig7_final.py`
* Results (`results/exp2/`):
  * `exp2_runs.csv`: every run, with a `valid` flag
  * `exp2_by_rate.csv`: mean/std/count per configuration and rate
  * `exp2_operating_points.csv`: SLO rule
  * `exp2_same_rate.csv`
  * `exp2_summary_table.csv`
  * `exp2_decode_step_static.csv`, `exp2_decode_step_fi016_vs_fi02.csv`, `exp2_decode_step_vs_batch.csv`
  * `exp2_server_crashes.csv`: one row per server, with crash flag and number of prefill batches
  * `exp2_zero_length_servers.csv`: one fresh server per row, 120 requests of about 5,000 tokens, half of them sharing a 4-token prefix (Sec. 4.5)
  * `joblogs/`: Slurm logs containing the per-run bench_serving metrics
  * `smoke/`, `decode_step/`
  * Raw bench JSONL and server logs are on the cluster only: `results/exp2/raw/` (104 MB)
* Figures (`results/exp2/figures/`):
  * `fig7_repro_noradix.png` (main), `fig7_repro_ctx4096.png`
  * `curves_sglang_{noradix,default,ctx4096,nocudagraph,fi016_default,ctx4096pfa2}.png`: ITL, TTFT and P99 TTFT vs request rate
  * `decode_step_static.png`
  * `fig7_sglang_*.png`: per-variant SLO-rule bars

Reproduce (on the login node, only `sbatch` is used): `bash $ROOT/exp2/scripts/submit_main.sh` (or `sbatch --export=ALL,VENV=sglang,BACKEND=triton,DATASET=variable,REPS=3,RATES="1 2 4 6",EXTRA_SERVER_ARGS=--disable-radix-cache,TAG=sglang__triton__variable__noradix $ROOT/exp2/scripts/run_exp2.sbatch`), then `sbatch $ROOT/exp2/scripts/analyze.sbatch`.

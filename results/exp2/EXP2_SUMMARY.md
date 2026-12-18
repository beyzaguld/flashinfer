# Experiment 2: End-to-end LLM serving (FlashInfer paper Sec. 4.1 / Fig. 7)

CS58010 Group 2, agent A. Runs on MareNostrum 5 ACC, 10-11 Dec 2026. All numbers below come from files in `results/exp2/`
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
| FlashInfer | "v0.2" | **0.2.0.post1** AOT wheel (cu124/torch2.4), plus a one-line compatibility patch (below). Extra config: **0.1.6**, which SGLang 0.3.4 shipped with |
| Triton / PyTorch / CUDA | Triton 3.0, PyTorch 2.4.0, CUDA 12.4 | triton 3.0.0, torch 2.4.0+cu124, CUDA 12.4 (exact) |
| Model | Llama 3.1 8B Instruct, fp16 | `unsloth/Meta-Llama-3.1-8B-Instruct` (ungated mirror, sha256 matches the HF LFS ids), `--dtype float16` |
| ShareGPT | ShareGPT_V3_unfiltered_cleaned_split.json | same file (672,837,942 B). bench_serving's ShareGPT sampler: prompt ≤ 1024 and prompt+output ≤ 2048 tokens. Mean prompt 220 tokens, mean output 186 tokens (real ShareGPT reply lengths) |
| Variable | prompt lengths uniform in 512-2048 | `--dataset-name random --random-input-len 2048 --random-range-ratio 0.25`: input uniform in [512, 2048] (mean 1316), **output uniform in [64, 256]** (mean 163, our choice; the paper does not say) |
| Arrivals / metric | P99 TTFT < 200 ms | Poisson arrivals, greedy decoding, `ignore_eos`. Request-rate sweep with N = clamp(100·rate, 300, 1200–2000) prompts per run. **3 repetitions** (seeds 1, 2, 3, the same for both backends) |

**Environments** (built offline, wheels in `$ROOT/wheels_sglang`, sha256 verified):
* `env/sglang`: sglang 0.3.4 + flashinfer 0.2.0.post1. SGLang 0.3.4 imports `flashinfer.decode._grouped_size_compiled_for_decode_kernels`, which 0.2 removed. We re-define it with the 0.1.6 semantics (`exp2/scripts/patch_sglang034_fi02.py`). With group size 4 this means Llama-8B decode uses the CUDA-core kernel. All other calls SGLang 0.3.4 makes (`begin_forward`, `forward`, `forward_return_lse`, `data_type=`, 3-D (k,v) tuples, sampling API) still exist in 0.2.0.post1 as deprecated aliases. Before benchmarking, greedy outputs of Triton and FlashInfer 0.2 were checked and are identical (`results/exp2/smoke/`). A second, optional patch (`patch_sglang034_prefill_backend.py`) lets an environment variable choose the paged-prefill backend. It is used only in the `ctx4096pfa2` run.
* `env/sglang_fi016`: the same, but with flashinfer 0.1.6 (no patch needed).
* Two cluster fixes were needed: `LD_LIBRARY_PATH` must include `/apps/ACC/SQLITE3` (the system sqlite is too old for `outlines`→`diskcache`), and a stub `pyairports` package (PyPI now only has an empty placeholder).

**Server configuration**, identical for both backends: SGLang defaults (mem_fraction 0.88, chunked prefill 8192, lpm schedule, CUDA graphs for decode batch ≤ 160, max 2049 running requests), plus `--dtype float16`. Client and server run in the same Slurm job on the same node (one H100 each).
**Main configuration = `--disable-radix-cache`** (variant `noradix`). The reason is the FlashInfer-0.2 crash in Sec. 4.5. The radix-cache hit rate in these workloads is only 1-2% (shared BOS/template tokens), and the radix-on runs (`default`) give the same numbers (Sec. 4.1).

Variants (raw directory names are `<env>__<backend>__<dataset>__<variant>`):

| variant | what | reps |
|---|---|---|
| `noradix` | **main**, paper-like: default context length (131072), radix cache off | 3 |
| `default` | SGLang defaults (radix cache on) | 3 (FlashInfer: crashed runs excluded) |
| `ctx4096` | `--context-length 4096` for both backends. All requests are ≤ 2304 tokens, so this changes no request. It removes a Triton CUDA-graph artifact (Sec. 4.2) | 3 |
| `nocudagraph` | `--disable-cuda-graph` ablation (radix on) at 2/4/8 req/s (ShareGPT) and 2/4 req/s (Variable) | 2 |
| `sglang_fi016 default` | FlashInfer 0.1.6 instead of 0.2.0.post1 | 2 |
| `ctx4096pfa2` | FlashInfer paged prefill forced to the FA2 template (crash diagnosis) | 3 |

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

Standard deviation over the 3 reps is ≤ 1.7 ms for ITL and ≤ 1.2 ms for TTFT at the selected points (`exp2_operating_points.csv`). Full curves are in `figures/curves_sglang_noradix.png`. FlashInfer vs. Triton at every common rate is in `exp2_same_rate.csv`.

**What reproduces, in the paper's exact software setup:** with SGLang 0.3.4, SGLang's FlashInfer backend gives clearly lower ITL than its Triton backend on both workloads, and the gap grows with load. Our ITL speedups (1.4-2.5x on ShareGPT at 4-8 req/s, 1.6-2.2x on Variable at 4-6 req/s) bracket the paper's 1.61x and come close to its 3.25x at the highest non-saturated rates. FlashInfer also sustains a much higher load: on Variable, Triton exceeds the TTFT SLO above 6 req/s, FlashInfer only above 10 req/s.

**What does not reproduce:**
* **TTFT on ShareGPT.** At low and moderate load, FlashInfer 0.2's TTFT is about 4-6 ms *higher* than Triton's (32.0 vs 28.4 ms at 4 req/s). FlashInfer wins TTFT only at ≥ 8 req/s, where Triton's slow decode steps delay the prefills. On Variable (long prompts) FlashInfer's TTFT is 3-15% lower (1.03-1.18x), as in the paper.
* **Absolute values and the SLO rule.** Our GPU has half the bandwidth, so our ITL floor at batch 1 is 11.7 ms (Sec. 4.4). The paper's 9.1 ms is impossible on our GPU. SGLang always schedules prefill first, so P99 TTFT stays below 200 ms until the server is deeply overloaded (ShareGPT 28-32 req/s, at only 65-76% of the offered throughput). At those rates batches exceed 160, decode runs without CUDA graphs, and ITL is 29-40 ms. The rule therefore lands in a saturated regime on our setup, and we report fixed-rate comparisons alongside it.
* **Most important:** the large Triton ITL in SGLang 0.3.4 is mostly **not** caused by attention-kernel quality. It is a CUDA-graph artifact of SGLang's Triton backend (next section).

## 4. Analysis

### 4.1 Radix cache does not matter for performance
At the same rates, `default` (radix on) and `noradix` agree within run-to-run noise. Examples: ShareGPT 8 req/s ITL Triton 33.8 / 33.9 ms, FI 13.3 / 13.3 ms. Variable 4 req/s ITL Triton 21.9 / 22.1, FI 13.8 / 13.9 (`exp2_same_rate.csv`). Switching the main config to `noradix` therefore changes no conclusion.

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

In SGLang 0.3.4, `triton_backend.py` sets `cuda_graph_max_seq_len = model_config.context_len` (131072 for Llama 3.1). The captured decode kernel then launches `cdiv(131072, 64) = 2048` KV blocks per (request, head group), almost all of which exit immediately. The step cost grows linearly with batch size, independent of the real sequence lengths. Without CUDA graphs, or with `--context-length 4096`, Triton is as fast as FlashInfer. This explains three observations:
1. Triton gets *faster* when CUDA graphs are disabled: ShareGPT 8 req/s ITL 14.5 ms without vs 33.9 ms with graphs (`nocudagraph`).
2. Triton's ITL curve is non-monotonic (peak 66 ms at 12-14 req/s, then 31-40 ms at 20-32 req/s). Above 160 running requests SGLang leaves the CUDA graph and runs eager, which removes the artifact.
3. The paper's Llama-3.1 runs used the same code and context length, so their Triton numbers very likely contain this artifact too. Note that Llama 3 (8K context) would not trigger it.

**Fair comparison (`ctx4096`, artifact removed, all other settings equal):**

| | ShareGPT 4 | 8 | 12 | 20 | 24 req/s | Variable 2 | 4 | 6 | 10 | 12 req/s |
|---|---|---|---|---|---|---|---|---|---|---|
| ITL Triton | 12.65 | 13.29 | 14.33 | 18.69 | 21.34 | 13.10 | 14.16 | 15.16 | 21.18 | 27.94 |
| ITL FlashInfer | 12.93 | 13.34 | 14.38 | 19.75 | 23.79 | 12.74 | 13.83 | 14.91 | 20.45 | 25.90 |
| ITL speedup FI | 0.98x | 1.00x | 1.00x | 0.95x | 0.90x | 1.03x | 1.02x | 1.02x | 1.04x | 1.08x |
| TTFT Triton | 26.3 | 26.4 | 26.9 | 28.9 | 30.1 | 51.7 | 55.6 | 58.4 | 66.9 | 74.1 |
| TTFT FlashInfer | 31.9 | 32.3 | 33.2 | 35.6 | 36.7 | 52.6 | 55.4 | 57.5 | 65.5 | 70.4 |

With the artifact removed, FlashInfer and Triton are **at parity**. On Variable (longer, more variable KV lengths) FlashInfer gains 2-8% in ITL and up to 5% in TTFT at higher load. On ShareGPT FlashInfer is up to 10% slower in ITL at ≥ 20 req/s (batches > 160, eager decode, see 4.3) and 5-6 ms slower in TTFT. This agrees with Exp1: FlashInfer's kernel advantage appears for skewed or long-KV batches and is small for short, balanced ones. In an 8B model the attention share of a decode step is small anyway (4.4).

### 4.3 FlashInfer 0.2 host overhead (link to Exp1) and FlashInfer 0.1.6 vs 0.2
* **Eager decode:** FlashInfer 0.2 costs +5.1 ms per decode step at batch 1 without CUDA graphs (16.78 vs 11.71 ms). That is ~160 µs per layer over 32 layers, which is the ~200 µs per-call host overhead measured in Exp1. FlashInfer 0.1.6 eager costs only +0.6 ms (12.30 vs 11.68 ms, `exp2_decode_step_fi016_vs_fi02.csv`). With CUDA graphs both versions are identical (≤ 0.05 ms difference).
* **Serving (ablation `nocudagraph`):** FlashInfer ITL rises from 13.3 to 18.4 ms (ShareGPT 8 req/s) and from 13.8 to 18.0 ms (Variable 4 req/s) without CUDA graphs. Its advantage therefore depends entirely on CUDA graphs. Prefill is never graphed in SGLang, so the same overhead shows up as **+5-7 ms TTFT on short ShareGPT prompts**: FlashInfer 0.2 TTFT is 30.7-39.7 ms vs 25.7-33.5 ms for FlashInfer 0.1.6 at the same rates. Above batch 160 (eager decode) FlashInfer 0.2's ITL is also worse than 0.1.6's (24 req/s: 23.6 vs 20.8 ms, 32 req/s: 35.9 vs 29.3 ms).
* On Variable (long prompts, compute-bound prefill) 0.1.6 and 0.2 are equal (TTFT 50.2 vs 50.2 ms, ITL 12.4-12.5 ms at 1 req/s).
* **In SGLang 0.3.4, FlashInfer 0.1.6 is equal to or better than FlashInfer 0.2 everywhere** (`curves_sglang_fi016_default.png`). The "FlashInfer 0.2" label in Fig. 7 adds nothing measurable over 0.1.6 in this engine.

### 4.4 Effect of our GPU's lower bandwidth (1.63 vs 3.35 TB/s)
* Decode of an 8B model at small batch is bound by reading the weights. 16.1 GB of fp16 weights at our measured 1.48 TB/s takes 10.9 ms, and we measure 11.7 ms per step at batch 1 (≈ 93% of achievable BW). On H100 SXM (3.35 TB/s) the floor is ~5-6 ms. This is why the paper's FlashInfer ITL (13.5 / 9.1 ms) can be reached at higher batch sizes, while our ITL can never go below ~11.7 ms.
* KV cache per token for Llama-3.1-8B is 32 layers × 8 KV heads × 128 × 2 (K,V) × 2 B = 128 KiB. At batch 32 with 1K-token contexts that is 4.3 GB per step against 16 GB of weights, so attention is only ~20% of a decode step. Even a perfect attention kernel can therefore change 8B ITL by only ~10-25% at these loads. A 3.25x ITL speedup (paper, Variable) cannot come from attention-kernel efficiency alone, which is consistent with the Triton artifact in 4.2.
* The half bandwidth makes everything memory-bound slower by up to ~2x, but it affects both backends equally. Ratios at the same batch size are comparable, absolute ms and request rates are not. Fixed request rates also correspond to roughly 2x larger running batches on our GPU than on H100 SXM.

### 4.5 Stability: FlashInfer 0.2.0.post1 + SGLang 0.3.4 crashes with the radix cache on
* With the radix cache on, FlashInfer-0.2 servers crashed with `CUDA error: an illegal memory access`: 14 of 20 server instances (`exp2_server_crashes.csv`). Every crash came right after a prefill whose prompt had a 1-7 token radix-cache hit, i.e. the ragged + paged(prefix) + `merge_state` path. Crashed runs (13 runs with failed requests) are excluded, and the server is restarted automatically.
* We saw **0 crashes** with Triton (13 servers), with FlashInfer 0.1.6 (4 servers), with `--disable-radix-cache` (8 servers, ~67k prefills), and with the paged prefill forced to the FA2 template (`ctx4096pfa2`, 15 runs). This points to the FA3-template (sm90) paged prefill in 0.2.0.post1 under SGLang 0.3.4's call pattern. SGLang ≥ 0.4.3 hard-codes `backend="fa2"` for exactly this wrapper.
* An isolated unit test of that call pattern (`exp2/bench/fi02_paged_prefill_test.py`, FA2 and FA3, page size 1, prefixes of 1-8 tokens, under compute-sanitizer and with poisoned index buffers) is clean and numerically correct (max error 2e-3). The bug needs the full server state, so it was documented and not chased further.
* Not reproducible with `CUDA_LAUNCH_BLOCKING=1` (3 runs), which suggests a race.

## 5. Limitations and deviations from the paper
* The GPU has half the memory bandwidth and less memory (64 GB). Absolute latencies and request rates are not comparable; ratios at the same batch size are.
* We used FlashInfer **0.2.0.post1** (release wheel) with a one-function compatibility shim, not the exact pre-release the paper used with SGLang 0.3.4. A newer SGLang was not needed because 0.3.4 runs with 0.2.0.post1. The radix-cache path is unstable with this combination (4.5).
* The main config disables the radix cache. Radix-on numbers are equal within noise (4.1).
* Choices the paper does not specify: Variable output lengths (uniform 64-256), number of prompts, Poisson arrivals, greedy decoding, `ignore_eos`.
* The paper's SLO rule selects saturated operating points on our hardware, so fixed-rate comparisons are given too.
* GPUs are shared nodes (one GPU per job, other jobs on the other GPUs). Variance over 3 seeds is small (σ ≤ 1.7 ms for ITL).
* The server-log "decode step vs batch" plots (`decode_step_vs_batch_*.png`) are approximate: SGLang logs throughput averaged over 40 steps, including prefills. The static benchmark in 4.2 is the exact measurement.
* **70B on 4x H100 (optional): skipped.** Streaming 140 GB of weights at the ~5 MB/s we got from the Mac would take ~8 h, which did not fit the budget.

## 6. Files
* Code (local `exp2/`, cluster `$ROOT/exp2/`):
  * `scripts/setup_sglang.sbatch`, `sglang_req.in/.lock`, `sglang_wheel_urls.txt`, `sglang_wheels.sha256`, `patch_sglang034_fi02.py`, `patch_sglang034_prefill_backend.py`, `env_sglang.sh`: offline environment
  * `scripts/run_exp2.sbatch`: one job = server + client sweep. Env vars `VENV, BACKEND, DATASET, RATES, REPS, REP_START, EXTRA_SERVER_ARGS, TAG`
  * `scripts/submit_main.sh`, `smoke_sglang.sbatch`, `verify_model.sbatch`, `bench_decode_step.sbatch`, `fi02_test.sbatch`, `analyze.sbatch`
  * `bench/bench_decode_step.py`, `bench/fi02_paged_prefill_test.py`
  * `analysis/exp2_analyze.py`, `analysis/exp2_fig7_final.py`
* Results (`results/exp2/`):
  * `exp2_runs.csv`: every run, with a `valid` flag
  * `exp2_by_rate.csv`: mean/std/count per configuration and rate
  * `exp2_operating_points.csv`: SLO rule
  * `exp2_same_rate.csv`
  * `exp2_summary_table.csv`
  * `exp2_decode_step_static.csv`, `exp2_decode_step_fi016_vs_fi02.csv`, `exp2_decode_step_vs_batch.csv`
  * `exp2_server_crashes.csv`
  * `joblogs/`: Slurm logs containing the per-run bench_serving metrics
  * `smoke/`, `decode_step/`
  * Raw bench JSONL and server logs are on the cluster only: `results/exp2/raw/` (104 MB)
* Figures (`results/exp2/figures/`):
  * `fig7_repro_noradix.png` (main), `fig7_repro_ctx4096.png`
  * `curves_sglang_{noradix,default,ctx4096,nocudagraph,fi016_default,ctx4096pfa2}.png`: ITL, TTFT and P99 TTFT vs request rate
  * `decode_step_static.png`
  * `fig7_sglang_*.png`: per-variant SLO-rule bars
* Environment marker for other agents: `$ROOT/env/sglang/READY`.

Reproduce (on the login node, only `sbatch` is used): `bash $ROOT/exp2/scripts/submit_main.sh` (or `sbatch --export=ALL,VENV=sglang,BACKEND=triton,DATASET=variable,REPS=3,RATES="1 2 4 6",EXTRA_SERVER_ARGS=--disable-radix-cache,TAG=sglang__triton__variable__noradix $ROOT/exp2/scripts/run_exp2.sbatch`), then `sbatch $ROOT/exp2/scripts/analyze.sbatch`.


## Appendix: running log (agent A)
- 2026-12-10 22:45 Streaming Llama-3.1-8B-Instruct (unsloth mirror) + ShareGPT to cluster.
- 22:50 Resolved sglang[srt]==0.3.4 deps with uv (exclude-newer 2024-10-25): vllm 0.5.5, torch 2.4.0+cu124, triton 3.0.0, transformers 4.45.2. Wheels in $ROOT/wheels_sglang (sha256 verified).
- 23:00 env/sglang ready (sglang 0.3.4 + flashinfer 0.2.0.post1, one-line compatibility patch). Fixes needed: LD_LIBRARY_PATH to /apps/ACC/SQLITE3 (old system sqlite), pyairports stub (package is now an empty placeholder on PyPI).
- 23:10 env/sglang_fi016 ready (same, but flashinfer 0.1.6 = the version SGLang 0.3.4 shipped with).
- 23:35 Model sha256 verified vs HF LFS oids; ShareGPT 672,837,942 B (94,145 conversations). Smoke test OK for both envs and both backends; greedy output identical for triton and flashinfer 0.2 (fi 0.1.6 differs in a few tokens, fp16 rounding). CUDA graphs captured by default.
- 23:40 Main sweep submitted (jobs 49976478-81): env/sglang, {flashinfer, triton} x {sharegpt, variable}, 3 reps.
- 23:45 Port clash (sglang binds port+1 for NCCL; adjacent job ids on one node) and a crash when /flush_cache hits during the server's internal warmup killed 3 jobs -> ports spaced by 10, wait for "fired up" log line; resubmitted.
- 00:05 FlashInfer-0.2 + SGLang-0.3.4 server crashed once (CUDA illegal memory access during a prefill with a 2-6 token cached prefix, Variable, rate 3, job 49976479). Not reproduced with CUDA_LAUNCH_BLOCKING=1 (rates 3-5), suggests a race. Run script now auto-restarts a crashed server and the analysis drops runs with failed requests. Raw data of the crashed job kept in results/exp2/raw_crashed_fl_var_49976479.
- 00:20 First curves: Triton ITL grows steeply with load (65 ms at 12 req/s) while FlashInfer stays 13-16 ms. --disable-cuda-graph ablation: Triton gets FASTER without CUDA graphs (14.5 ms at 8 req/s) and FlashInfer slower (18 ms). Cause found in sglang 0.3.4 triton_backend.py: under CUDA graph the decode kernel grid is sized for cuda_graph_max_seq_len = model context_len = 131072 (Llama 3.1), i.e. cdiv(131072, 64) blocks per (request, head-group), nearly all exiting early. Batches >160 run without graph (max captured bs=160), which explains the non-monotonic Triton ITL at 16-20 req/s.
- 00:25 Added variant ctx4096 (--context-length 4096 for both backends; all requests are <= 2304 tokens) to remove that artifact. Also FlashInfer/Triton P99 TTFT stays far below 200 ms up to 20 req/s (SGLang schedules prefill first), so the paper's selection rule needs rates beyond 20: extension jobs submitted.
- 00:50 FlashInfer-0.2 server crashes recur (6 crashes by now, all "illegal memory access" right after a prefill whose prompt had a 1-7 token radix-cache hit, i.e. the ragged+paged(prefix)+merge_state path). Never with Triton, never with FlashInfer 0.1.6. Isolated unit test of the FA3/FA2 paged prefill with 1-8 token prefixes (exp2/bench/fi02_paged_prefill_test.py, incl. compute-sanitizer and poisoned index buffers) is clean, so the bug needs the full server state; not chased further. Stress test with --disable-radix-cache: 0 crashes in 18 runs at 12-28 req/s. => main configuration switched to --disable-radix-cache for BOTH backends (cache hit rate in these workloads is only 1-2%, so no prefix reuse is lost); radix-on runs are kept as a cross-check. Script fixes: stop_server under set -e, REP_START.
- 02:00 No-radix main sweeps (3 reps, reps split into parallel jobs), static decode-step benchmark (both FlashInfer versions), final analysis. All jobs finished.

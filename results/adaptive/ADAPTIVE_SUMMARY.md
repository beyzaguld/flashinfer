# Improvement: workload-aware adaptive attention dispatch + a low-overhead launch path for FlashInfer

CS58010 Group 2. MareNostrum 5 ACC, one H100 64 GB HBM2e per job, 10-11 Dec 2026.
Code: `improve_adaptive/`. Results: `results/adaptive/` (both mirrored at `/gpfs/projects/etur76/flashinfer-repro/`).
Unless another source is named, every number below comes from a CSV in `results/adaptive/` (file named next to each table). Numbers against the CUDA-core baseline are computed from the per-workload times in `dispatch_picks.csv`.

## Baselines
Decode is compared with two static baselines:
* **Always CUDA-core.** This is what SGLang 0.3.4 runs. It decodes GQA group sizes 1, 2, 4 and 8 on CUDA cores, so Llama 3.1 8B (group size 4) uses CUDA cores at every batch size. SGLang 0.4.3 uses tensor cores only for group sizes above 4, so it also keeps CUDA cores for this model.
* **Static GQA rule.** Tensor cores iff the GQA group size is ≥ 4. This is a stronger static baseline defined in this project, not SGLang's default. The dispatcher was trained and guarded against it.

Prefill is compared with FlashInfer's ragged kernel with the FA3 template, which the wrapper's "auto" backend selects on sm90. SGLang 0.3.4 uses the ragged wrapper only for batches with at least 4,096 total tokens.

The CSV files and the figures use the older label "SGLang default" for the static GQA rule (decode) and for the FA3 template (prefill).

SGLang uses page size 1. The grid and the simulation use pages of 16 and 256, so neither pool is SGLang's own layout.

## TL;DR
1. **No single attention kernel is best.** The grid times 11 decode variants and 4 prefill variants on 2,316 decode and 1,881 prefill workloads (32,606 measurements). The best kernel changes with batch size, length skew and GQA group size (`fig_best_*.png`).
2. **The dispatcher.** Once per step, at plan time, it computes 10 features from the host-side length array and walks a decision tree of depth 1 to 6. It costs 7-10 µs (median) and at most 19 µs (p99) inside the simulated serving loop. Geometric-mean speedup on held-out workloads:

   | regime | over the static GQA rule: tree / oracle | over always CUDA-core: static rule / tree / oracle |
   |---|---|---|
   | decode, page 16, CUDA-graph plan | 1.014 / 1.021 | 1.057 / 1.072 / 1.079 |
   | decode, page 256 (FlashInfer + FA2), CUDA-graph plan | 1.035 / 1.044 | 1.164 / 1.205 / 1.215 |
   | decode, any library (upper bound) | 1.053 / 1.065 | 1.008 / 1.062 / 1.074 |

   For prefill GPU time the speedup over the FA3 template is 1.027 (oracle 1.038). Under CUDA-graph plans, most of the gain over CUDA-core decode comes from the static rule. Per-batch dispatch adds 1.4-3.5%.
3. **FlashInfer 0.2.0's eager overhead is mainly in `run()`, which is called once per layer.** A decode `run()` costs 184-234 µs of host time per call and a prefill `run()` 191-194 µs. FA2/FA3 need 11-18 µs. `FastRun` records the op's arguments once per plan and calls the underlying function directly. This brings the launch time to 13-15 µs, and the output is bit-identical on all 22,290 FlashInfer measurements.
4. **Simulated serving decode** (Llama 3.1 8B shapes, 32 layers, 1,974 steps, batch size 1-204, page 16):
   * CUDA graphs, full layer: 17.255 ms with CUDA cores (the SGLang 0.3.4 kernel), 16.730 ms with tensor cores, 16.573 ms with the dispatcher. A static switch to tensor cores cuts the step time by 3.0%, and dispatch cuts it by a further 0.9%.
   * CUDA graphs, attention only: the dispatcher is 1.116× faster than CUDA cores and 1.024× faster than tensor cores.
   * Eager, attention only: FastRun alone gives 1.40× on CUDA cores and 1.58× on tensor cores. With the dispatcher the totals are 1.56× and 1.62×.
   * Eager, full layer: FastRun alone gives 1.4% on either kernel. The GEMMs hide most of the host overhead.

## 1. Motivation (from Exp1)
Exp1 (`results/EXP1_REPORT.md`) found the following:
* FlashInfer wins on skewed batches.
* FA2/FA3 win on tiny batches and short sequences (1.1-1.4×).
* FA3 wins prefill at large batch with len ≥ 1024.
* With the normal plan, FlashInfer's tensor-core decode clearly beats its CUDA-core decode for GQA-4 only at large batch. The grid below shows that with the CUDA-graph plan it also wins at small batch.
* Eager FlashInfer calls cost ~200 µs of host time.

So the best kernel depends on the batch. FlashInfer's own scheduler (paper Sec. 3.3.1, Algorithm 1) balances work *inside* one kernel. Its tile-size heuristic (Sec. 3.2.2) picks a tile from the average query length and hardware limits. Neither chooses *which* kernel, which library, or which FlashInfer configuration should run a given batch. SGLang 0.3.4 makes one static choice per model: CUDA-core decode for group sizes 1, 2, 4 and 8, and prefill backend "auto" (the FA3 template on sm90).

## 2. Design
**Where the decision is made.** At plan time, once per generation step, the engine already holds the per-request KV lengths on the host (`seq_lens_cpu` in SGLang). The decision is then reused by all 32 layers, exactly like FlashInfer's plan info. The decision itself is not captured in a CUDA graph. For graph mode, the engine captures one graph per (batch size, candidate) and replays the chosen one, which is cheap in memory because the graphs share a pool.

**Features** (`dispatcher.features`, O(batch), pure Python or numpy):
* log2 of batch size, mean, max and sum of lengths
* CV of lengths, max/mean
* GQA group, log2 KV heads, log2(sum × KV heads) as a KV-bytes proxy
* log2(batch × KV heads / 132 SMs) as a CTA-fill proxy

**Candidate pools ("regimes").** A pool only contains kernels that read the *same* KV layout, so switching between them costs nothing at runtime. The one exception is `decode_all`, which (like Exp1 and the paper) gives each library its preferred layout and is an upper bound.

| regime | candidates | cost |
|---|---|---|
| decode_p16_graph | FI-CC-G, FI-TC-G (FlashInfer CUDA-core / tensor-core decode, page 16, wrapper in CUDA-graph mode, which forces split-KV and pads the grid) | GPU time |
| decode_p16_eager | FI-CC, FI-TC (normal plan) | GPU time |
| decode_p256_graph / _eager | FI-CC[-G]-p256, FI-TC[-G]-p256, FA2-paged256, all on one shared page-256 (K, V) cache | GPU time |
| decode_all | FI-CC, FI-TC (page 16), FA2 and FA3 (contiguous padded cache), FA2-paged256 | GPU time |
| prefill_gpu | FI-R-FA2, FI-R-FA3 (FlashInfer ragged, FA2/FA3 template), FA2, FA3 varlen, all on the same ragged q/k/v | GPU time |
| prefill_eager | same | eager per-call time + plan/32 (stock FlashInfer run path) |
| prefill_eager_fast | same | same, with FastRun |

**Policies compared:**
* the static baseline: static GQA rule for decode, FA3 template for prefill
* each static kernel (always CUDA-core decode is the SGLang 0.3.4 choice)
* the best static kernel (picked on train)
* hand-written rules, written from Exp1 and the training heatmaps (`rules()`)
* a cost-sensitive CART tree: label = fastest kernel, weight = log(2nd best / best), depth chosen by 5-fold CV grouped by (batch, mean length), taking the smallest depth within 0.5% of the best CV regret
* a **guarded tree**: a leaf keeps its choice only if it beats the static baseline by ≥ 1% on its training samples, otherwise it falls back to the baseline. This is the deployed model. Guarding the same trees against CUDA cores instead changes the held-out speedups by at most 0.002, so the deployed tree can be compared with either baseline.
* a per-kernel log-linear cost model (ridge on the features → argmin; deployable)
* per-kernel gradient-boosted regressors (not µs-cheap; included for reference)
* the oracle

**Low-overhead launch path** (`fastpath.FastRun`): after each `plan()`, a dry run records the custom-op argument list without launching anything. Each layer then calls `CustomOpDef._init_fn(*args)`, substituting only q, k and v. The kernel and plan info are the same, and so are the outputs (checked with `torch.equal`). It needs no change to FlashInfer. It needs one dry run per plan, which is included in the simulated step times. It supports paged decode and ragged prefill, and it was not tested inside a captured CUDA graph.

## 3. Evaluation setup
* **Kernel grid** (`bench_grid.py`):
  * fp16, head dim 128, 32 query heads, MHA (32 KV heads) / GQA-4 (8) / GQA-8 (4).
  * GPU time is measured with CUDA events around one call, with L2 flushed and a sleep kernel (≥ 3× the measured launch time) queued in front so host latency cannot leak in. The median of 20 calls is used.
  * Cross-check: FI-CC at batch 1, length 128, MHA gives 10.5 µs, vs 10.6 µs with Exp1's profiler method.
  * Host timings: `plan_us`, `launch_us` (time until `run()` returns, GPU kept busy) and `eager_us` (20 back-to-back calls). These are measured with both the stock and the fast path.
  * Outputs are checked against an fp32 reference on sampled requests before timing. Max abs error is 1.6e-3 for decode and 2.4e-3 for prefill. Nine prefill workloads (36 rows) could not be checked, because all their sampled requests are longer than 4,096 tokens.
* **Training set:**
  * batch sizes {1, 2, 4, 8, 16, 32, 64, 128, 256}
  * mean lengths {128 … 8192} for decode and {128 … 4096} for prefill (≤ 262k tokens)
  * length distributions constant / uniform (2 seeds) / skewed (Exp1's Zipf, 3 seeds); KV cache ≤ 6 GB
  * 1,092 decode and 900 prefill workloads
* **Held-out sets:**
  * (a) `test_unseen`: unseen batch sizes {3, 6, 12, 24, 48, 96, 192}, unseen mean lengths {192, 384, …, 6144}, seeds 100-101, all four distributions
  * (b) `test_lognormal`: training sizes with a log-normal length distribution (σ = 1.0, CV 1.31, ShareGPT-like heavy tail; our assumption, the ShareGPT file was not available), seeds 200-201. **No log-normal batch is in the training set.**
  * (a) has 860 decode and 684 prefill workloads, (b) has 364 decode and 297 prefill workloads. Together: 1,224 decode and 981 prefill workloads.
* **Data hygiene:**
  * One node (as07r3b28) had a host about 4.5× slower than the others: FA launch 79 µs vs 11-18 µs elsewhere. Its prefill-train data was discarded (`raw_bad/`), re-measured on other nodes, and the bench now sizes the sleep kernel to the launch time.
  * CV tolerance sensitivity: with 0.1% instead of 0.5%, the trees get deeper. Held-out results change by at most about 0.4% for the decode and prefill regimes, except prefill_eager_fast, which goes from 0.995× to 1.005×. We kept 0.5%, which was chosen before looking at test results.
* **Simulated serving steps** (`sim_step.py`):
  * Llama-3.1-8B shapes: 32 layers, 32/8 heads, hidden 4096, MLP 14336.
  * Trace: Poisson arrivals with a rising-then-draining rate. Prompts are log-normal with mean 900 and outputs log-normal with mean 300, admitted under max batch 256 and a 262k-token KV budget. This gives 1,974 decode steps, batch 1-204, max context 8,363.
  * KV pages persist per request and come from a shuffled free list; layers cycle over 8 KV copies so small batches cannot stay resident in L2.
  * Every policy runs every step: sync → decision → one plan → 32 layers → sync.
  * Two layer variants: attention only, or a full layer (QKV GEMM, attention, O GEMM, gate/up GEMM, SiLU·mul, down GEMM).
  * Graph mode: one CUDA graph per (batch size, candidate) holding all 32 layers, captured before timing (as SGLang does at start-up); plan runs outside the graph every step.

## 4. Results

### 4.1 Host overhead and the fast path (`launch_overhead.csv`, `fig_launch_overhead.png`; medians over the training workloads)
| kernel | stock `run()` launch µs | FastRun launch µs | `plan()` µs |
|---|---|---|---|
| decode FI-CC / FI-CC-G | 184 / 184 | 14.8 / 14.8 | 55 / 63 |
| decode FI-TC / FI-TC-G | 232 / 234 | 15.0 / 15.3 | 47 / 54 |
| prefill FI-R-FA2 / FI-R-FA3 | 194 / 191 | 13.0 / 13.3 | 69 / **340** |
| decode FA2 / FA3 | 12.3 / 10.8 | - | - |
| prefill FA2 / FA3 | 18.3 / 17.2 | - | - |

FlashInfer's eager cost is per `run()`, so plan reuse across layers does **not** amortize it. FastRun brings FlashInfer to FA's level, with outputs bit-identical on 22,290 rows. The FA3-template prefill `plan()` costs 340 µs (383 µs as the median over all workloads), which matters for eager prefill with few layers.

FastRun skips both the `torch.library.custom_op` layer and the per-call Python checks. The split between the two was not measured. FlashInfer 0.1.6 has no custom-op layer. In SGLang it adds 0.6 ms per eager decode step at batch 1 over CUDA graphs, against 5.1 ms for 0.2.0 (`results/exp2/exp2_decode_step_fi016_vs_fi02.csv`).

Cost of the CUDA-graph-compatible plan, which forces split-KV (from `raw/decode_*`), as the geomean GPU-time ratio of graph mode to normal plan on page 16:
* FI-TC: 1.139× at batch 1, 1.043× over all workloads, at most 1.54× on one workload
* FI-CC: 1.196× at batch 1, 1.078× over all workloads, at most 1.73× on one workload

This is a hidden cost of FlashInfer's CUDA-graph compatibility (paper Sec. 3.3.1) at small batch. With the normal plan, FI-TC on page 256 is 2.2% faster than on page 16 (ratio 0.978), while FI-CC is 3.5% slower (ratio 1.035).

### 4.2 Kernel-level dispatch on held-out workloads (`dispatch_eval.csv`, set = test_all; `fig_speedup_bars.png`, `fig_regret_cdf.png`)
GM = geometric-mean speedup over the static baseline (static GQA rule for decode, FA3 template for prefill); "total" = ratio of summed time; regret = time / oracle time.

| regime | n | best static GM | hand rules GM | **guarded tree GM** | oracle GM | tree GM regret | tree p95 regret | tree worst slowdown vs baseline | tree total-time speedup |
|---|---|---|---|---|---|---|---|---|---|
| decode_p16_graph | 1224 | 0.987 | 0.981 | **1.014** | 1.021 | 1.006 | 1.049 | 1.083 | 1.015 |
| decode_p16_eager | 1224 | 0.991 | 1.009 | **1.018** | 1.029 | 1.011 | 1.059 | 1.165 | 1.007 |
| decode_p256_graph | 1224 | 0.988 | 0.932 | **1.035** | 1.044 | 1.009 | 1.040 | 1.604 | 1.003 |
| decode_p256_eager | 1224 | 0.991 | 0.979 | **1.015** | 1.023 | 1.008 | 1.051 | 1.150 | 1.012 |
| decode_all | 1109 | 0.990 | 1.016 | **1.053** | 1.065 | 1.011 | 1.072 | 1.229 | 1.014 |
| prefill_gpu | 981 | 1.000 | 1.005 | **1.027** | 1.038 | 1.011 | 1.071 | 1.120 | 1.022 |
| prefill_eager (stock FI) | 981 | 1.511 (FA3) | 1.620 | **1.626** | 1.656 | 1.018 | 1.126 | 1.361 | 1.039 |
| prefill_eager_fast | 981 | 1.000 | 1.025 | 0.995 | 1.051 | 1.057 | 1.296 | 1.841 | 0.998 |

The same decode workloads against always CUDA-core, the SGLang 0.3.4 choice (from `dispatch_picks.csv`; GM speedup, ratio of summed time in brackets):

| regime | n | static GQA rule | guarded tree | oracle | tree worst slowdown vs CUDA-core |
|---|---|---|---|---|---|
| decode_p16_graph | 1224 | 1.057 (1.101) | **1.072 (1.118)** | 1.079 (1.123) | 1.40 |
| decode_p16_eager | 1224 | 1.019 (1.094) | **1.036 (1.102)** | 1.048 (1.116) | 1.70 |
| decode_p256_graph | 1224 | 1.164 (1.125) | **1.205 (1.128)** | 1.215 (1.143) | 1.41 |
| decode_p256_eager | 1224 | 1.071 (1.094) | **1.087 (1.107)** | 1.096 (1.113) | 1.35 |
| decode_all | 1109 | 1.008 (1.019) | **1.062 (1.033)** | 1.074 (1.041) | 1.25 |
| decode_p16_graph, GQA-4 only | 418 | 1.063 (1.201) | **1.089 (1.227)** | 1.098 (1.232) | 1.37 |
| decode_p256_graph, GQA-4 only | 418 | 1.190 (1.224) | **1.250 (1.245)** | 1.258 (1.249) | 1.16 |

GQA-4 is the head layout of Llama 3.1 8B. For MHA the two baselines are the same kernel.

The guarded tree's GM speedup on each held-out subset:

| regime | test_unseen (guarded / oracle) | test_lognormal (guarded / oracle) |
|---|---|---|
| decode_p16_graph | 1.011 / 1.018 | 1.022 / 1.028 |
| decode_p256_graph | 1.028 / 1.036 | 1.052 / 1.064 |
| decode_all | 1.048 / 1.060 | 1.068 / 1.079 |
| prefill_gpu | 1.034 / 1.044 | 1.010 / 1.025 |

**Reading the results**
* The tree captures 60-95% of the oracle headroom over the static baseline in 7 of 8 regimes. In the decode regimes it is within 2% of the oracle on 83-89% of workloads, against 44-77% for the static GQA rule.
* It generalizes to the unseen log-normal distribution. The decode gains there are larger than on test_unseen; the prefill_gpu gain is smaller.
* For decode, no single static kernel beats the static GQA rule (at most 0.992). Always tensor-core does beat always CUDA-core under CUDA-graph plans.
* The learned tree beats the hand-written rules in 7 of 8 regimes. The hand rules lose to the static GQA rule on decode_p256_graph (0.932), because choosing between FA2-paged and FlashInfer is not obvious by hand.
* The log-linear cost model is worse than the tree in 7 of 8 regimes (0.989-1.037 on decode) and has much worse worst cases (up to 2.3× slowdown). GBT is no better than the tree, except on prefill_eager_fast (1.028).
* **Time-weighted gains over the static baseline are smaller** (1.003-1.022 in the six GPU-time regimes) than the geomean gains. Under CUDA-graph plans on page 16, 58% of the oracle headroom is GQA decode at batch 48-128, where CUDA cores win on skewed batches (up to 1.7×). In the cross-library pool, 46% is GQA decode at batch 1-8, where FA3 or CUDA cores often beat tensor cores.
* **The prefill_eager gain is host overhead, not kernel choice.** FastRun alone, with the baseline kernel, gives 1.620× over stock FlashInfer, against 1.626× for the dispatcher without FastRun. The dispatcher gives 4.75× on the 282 workloads with fewer than 4,096 total tokens and 1.056× on the 699 larger ones. SGLang 0.3.4 uses the ragged kernel only for the larger ones.
* **Failures:**
  * prefill_eager_fast: with FastRun the dispatcher does not beat the baseline (0.995). Cross-validation picked a depth-1 tree that underfits. The log-linear model reaches 1.025.
  * Worst cases: one decode_p256_graph workload is 1.60× slower than the static GQA rule, and prefill_eager_fast reaches 1.84×. The guard does not remove all of these.
* Learned trees are small and interpretable (`improve_adaptive/models.json`). For example, decode_p16_graph says: use FI-CC-G instead of FI-TC-G for GQA when the batch does not fill the GPU (batch × KV heads ≲ 5.5 × 132) and lengths are skewed (CV > 0.2), or when max length ≤ 360. Otherwise it keeps the static GQA rule.

### 4.3 Simulated serving decode steps (`sim_table_*.csv`, `fig_sim_*.png`; mean step latency in ms, 1,974 steps)
Page-16 pool, Llama 3.1 8B (GQA-4). SGLang 0.3.4 runs the CUDA-core kernel for this model; the static GQA rule selects tensor cores. E = eager, G = CUDA graph.

| policy | attn-only, all steps | attn-only, batch 1-4 | attn-only, batch 17-64 | full layer, all | full layer, batch 17-64 |
|---|---|---|---|---|---|
| E: FI-CC stock (SGLang 0.3.4 kernel) | 9.206 | 6.092 | 6.422 | 17.823 | 15.371 |
| E: FI-TC stock (static GQA rule) | 9.556 | 7.678 | 7.834 | 17.315 | 15.736 |
| E: FI-CC + FastRun | 6.553 | 0.686 | 4.322 | 17.578 | 15.140 |
| E: FI-TC + FastRun | 6.037 | 0.748 | 4.698 | 17.068 | 15.523 |
| **E: Adaptive + FastRun** | **5.884** | **0.674** | **4.307** | **16.918** | **15.129** |
| G: FI-CC-G (SGLang 0.3.4 kernel) | 6.561 | 0.873 | 4.218 | 17.255 | 14.667 |
| G: FI-TC-G (static GQA rule) | 6.017 | 0.628 | 4.665 | 16.730 | 15.112 |
| **G: Adaptive** | **5.877** | 0.641 | **4.201** | **16.573** | **14.629** |

Speedups from the same data:

| comparison | attn-only, all steps | attn-only, batch 1-4 | attn-only, batch 17-64 | full layer, all | full layer, batch 17-64 |
|---|---|---|---|---|---|
| E: FastRun alone, on FI-CC | 1.405 | 8.88 | 1.486 | 1.014 | 1.015 |
| E: FastRun alone, on FI-TC | 1.583 | 10.27 | 1.667 | 1.014 | 1.014 |
| E: Adaptive + FastRun vs FI-CC stock | 1.565 | 9.04 | 1.491 | 1.054 | 1.016 |
| E: Adaptive + FastRun vs FI-TC stock | 1.624 | 11.40 | 1.819 | 1.023 | 1.040 |
| E: Adaptive + FastRun vs FI-TC + FastRun | 1.026 | 1.110 | 1.091 | 1.009 | 1.026 |
| G: static GQA rule vs FI-CC-G | 1.090 | 1.390 | 0.904 | 1.031 | 0.971 |
| G: Adaptive vs FI-CC-G | 1.116 | 1.363 | 1.004 | 1.041 | 1.003 |
| G: Adaptive vs FI-TC-G | 1.024 | 0.980 | 1.111 | 1.010 | 1.033 |

Page-256 shared pool, where the dispatcher can also pick FA2-paged (mean step latency in ms):

| setting | FI-CC | FI-TC | Adaptive | speedup vs FI-CC | speedup vs FI-TC |
|---|---|---|---|---|---|
| attention only, eager (Adaptive with FastRun) | 9.032 | 9.390 | 5.862 | 1.541 | 1.602 |
| full layer, eager (Adaptive with FastRun) | 17.772 | 17.264 | 16.904 | 1.051 | 1.021 |
| attention only, graph | 6.761 | 5.944 | 5.915 | 1.143 | 1.005 |
| full layer, graph | 17.440 | 16.640 | 16.621 | 1.049 | 1.001 |

Dispatcher time inside the loop (sync → decision): 7.3-10.0 µs median, ≤ 18.7 µs p99 (`*|disp_us` columns). In a hot loop it takes about 1.3 / 2.7 / 7.2 µs at batch 3 / 48 / 204 (simulation job logs on the cluster).

**Reading the simulation**
* In eager mode the launch path is what matters. FlashInfer's 180-230 µs per call makes attention-only steps host-bound at small and medium batch. FastRun has no effect under CUDA graphs.
* With the GEMMs of an 8B model, the GPU is busy long enough (more than 0.3 ms per layer) that host overhead mostly overlaps. The eager full-layer gain is then 1.4% from FastRun, plus 0.9% from dispatch over the static GQA rule.
* SGLang 0.3.4's fixed CUDA-core decode is slow for this model at large batch. At batch 129-204 under CUDA graphs, tensor cores are 1.21× faster for attention (16.517 against 19.951 ms) and 1.12× for the full layer (28.021 against 31.426 ms).
* Under CUDA graphs the dispatcher picks CUDA cores for all 543 steps at batch 17-64. It gains 3.3% there over the static GQA rule (full layer), but it runs the same kernel as SGLang 0.3.4. Its gain over that kernel is at batch above 64 and at small batch.
* The dispatcher loses 2-3% to tensor cores at batch ≤ 16 in attention-only steps, and at most 0.1% with the full layer. The same choices are faster in the kernel timings, so this is a transfer error. A likely cause, not tested, is that the training timings flush the L2 cache.
* The page-256 gain of the kernel grid does not carry over to the simulation. There the dispatcher gives no gain over static tensor cores under CUDA graphs (1.005 attention only, 1.001 full layer) and is about 8% slower at batch ≤ 16 in attention-only steps.

## 5. Limitations
* This is a **dispatch layer, not a new kernel**. Its ceiling is the oracle over existing kernels. On H100, that ceiling over the static GQA rule is only 2-7% in geomean (1.6-2.2% time-weighted) for decode, and 4% for prefill GPU time over the FA3 template.
* Cross-library decode dispatch (`decode_all`) assumes the KV cache is available in each library's preferred layout, which a real engine does not have. FA3 at commit c1d146c has no paged KV. FA2 needs pages of ≥ 256 tokens. The layout-compatible pools are the realistic ones and have less headroom.
* Training and test use the same GPU type, fp16, head dim 128, and 32 query heads. Retraining for a new GPU or model takes about 20 GPU-minutes on 8 GPUs (grid) plus about 1 minute of CPU (trees).
* The simulation is not a serving engine. There is no sampling, no prefill interleaving, weights are shared across layers, and no real ShareGPT data was used. The dispatcher was not integrated into SGLang; the server build in `improve_tree/` removes the custom-op layer instead of using FastRun.
* SGLang uses page size 1. Pages of 16 and 256 were measured here.
* Kernel times are L2-flushed. In real serving some KV may be L2-resident.
* The FastRun approach depends on FlashInfer 0.2.0 internals (`_cached_module`, `CustomOpDef._init_fn`).

## 6. Novelty vs the paper
FlashInfer balances work *inside* its own kernel: Algorithm 1 (a Stream-K-like work split) plus a tile-size heuristic based on query length and hardware limits. The engine still picks one backend and configuration statically. The dispatch layer sits above that and chooses, **per batch at plan time**:
* the library (FlashInfer vs FA2/FA3)
* the FlashInfer decode variant (CUDA-core vs tensor-core)
* the prefill template (FA2 vs FA3)

It uses a learned, guarded model with µs overhead and explicitly accounts for graph-mode plans and host overhead. The closest related work is FlashDecoding++'s heuristic dataflow selection for GEMMs. The evaluation also exposed an eager host-overhead bottleneck, which FastRun removes, and measured the cost of FlashInfer's graph-compatible plan at small batch (1.14× and 1.20× in geomean at batch 1).

## 7. Files
* `improve_adaptive/bench_grid.py`: kernel grid (correctness, GPU/host timing)
* `improve_adaptive/grid.sbatch`, `sim.sbatch`: job scripts
* `improve_adaptive/fastpath.py`: FastRun
* `improve_adaptive/dispatcher.py`: runtime features, tree walker and guarded fallback
* `improve_adaptive/models.json`: deployed guarded trees; `*_unguarded` are the plain trees
* `improve_adaptive/train_dispatch.py`: training, CV and held-out evaluation
* `improve_adaptive/sim_step.py`: simulated serving steps
* `improve_adaptive/plot_adaptive.py`: figures
* `results/adaptive/raw/*.csv`: all measurements (decode/prefill × train/test/lognorm). `raw_bad/` (cluster only) holds the discarded slow-node data.
* `results/adaptive/dispatch_eval.csv`: all policies × regimes × sets
* `results/adaptive/dispatch_picks.csv`: per-workload choices
* `results/adaptive/dispatch_cv.json`: CV regrets and selected depths
* `results/adaptive/sim_*.csv`, `sim_table_*.csv`: simulation
* Figures:
  * `fig_best_<regime>.png`: best-kernel heatmaps, training grid, annotated with speedup over the static baseline (labelled "SGLang default")
  * `fig_speedup_bars.png`
  * `fig_regret_cdf.png`
  * `fig_sim_{p16,p256}_{attn,model}.png`
  * `fig_launch_overhead.png`

## 8. Reproduction
```bash
# on MN5 (all compute through sbatch), from $ROOT=/gpfs/projects/etur76/flashinfer-repro
S=improve_adaptive/grid.sbatch; O=results/adaptive/raw
for i in 0 1 2 3; do sbatch -J B_dtr$i $S --out $O/decode_train_$i.csv --modes decode --shard $i/4 --seeds 0,1,2; done
for i in 0 1; do sbatch -J B_ptr$i $S --out $O/prefill_train_$i.csv --modes prefill --mean-lens 128,256,512,1024,2048,4096 --shard $i/2 --seeds 0,1,2; done
for i in 0 1; do sbatch -J B_dte$i $S --out $O/decode_test_$i.csv --modes decode --batch-sizes 3,6,12,24,48,96,192 --mean-lens 192,384,768,1536,3072,6144 --dists constant,uniform,skewed,lognormal --seeds 100,101 --shard $i/2; done
sbatch -J B_pte0 $S --out $O/prefill_test_0.csv --modes prefill --batch-sizes 3,6,12,24,48,96,192 --mean-lens 192,384,768,1536,3072 --dists constant,uniform,skewed,lognormal --seeds 100,101
for i in 0 1; do sbatch -J B_dln$i $S --out $O/decode_lognorm_$i.csv --modes decode --dists lognormal --seeds 200,201 --shard $i/2; done
sbatch -J B_pln0 $S --out $O/prefill_lognorm_0.csv --modes prefill --mean-lens 128,256,512,1024,2048,4096 --dists lognormal --seeds 200,201
# training + evaluation (CPU only; scikit-learn 1.x, pandas, numpy)
python improve_adaptive/train_dispatch.py --raw results/adaptive/raw --out results/adaptive --models improve_adaptive/models.json
# simulated serving steps (needs models.json)
for p in p16 p256; do for g in 0 1; do sbatch -J B_sim_${p}_g$g improve_adaptive/sim.sbatch --pool $p --gemm $g --steps 2000 \
  --out results/adaptive/sim_${p}_$([ $g = 1 ] && echo model || echo attn).csv; done; done
python improve_adaptive/plot_adaptive.py --res results/adaptive
```
Each grid shard takes 4-25 min on one H100, and each simulation 5-8 min.

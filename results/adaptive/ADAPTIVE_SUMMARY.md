# Improvement: workload-aware adaptive attention dispatch + a low-overhead launch path for FlashInfer

CS58010 Group 2, agent B. MareNostrum 5 ACC, one H100 64 GB HBM2e per job, 10-11 Dec 2026.
Code: `improve_adaptive/`. Results: `results/adaptive/` (both mirrored at `/gpfs/projects/etur76/flashinfer-repro/`).
Every number below comes from a CSV in `results/adaptive/` (file named next to each table).

## TL;DR
1. **No single attention kernel is best.** We timed 9 decode and 4 prefill candidates on 3,880 decode and 1,881 prefill workloads (32,606 measurements, all verified against an fp32 reference). The per-workload best kernel changes with batch size, length skew and GQA group size (`fig_best_*.png`).
2. **The dispatcher.** Once per step, at plan time, it computes 10 features from the host-side length array and walks a depth-1 to depth-6 decision tree. It costs **1.3-7.3 µs** per decision (hot loop, batch 3-204) and **7-10 µs median, 19 µs p99** inside the serving loop. On **held-out** workloads (unseen batch sizes, lengths, seeds and an unseen log-normal length distribution), it closes most of the gap between SGLang's default heuristic and the per-workload oracle:
   * decode under CUDA graphs: 1.014× vs oracle 1.021×
   * decode in a shared page-256 pool (FlashInfer + FA2): 1.035× vs 1.044×
   * cross-library decode: 1.053× vs 1.065×
   * prefill GPU time: 1.027× vs 1.038×

   All are geometric means. The headroom itself is small: SGLang's "tensor cores iff GQA group ≥ 4" rule is already near-optimal on most workloads.
3. **A bigger, unplanned finding: FlashInfer 0.2.0's eager overhead is in `run()`, not in `plan()`.** `run()` costs 184-234 µs of host time per call (decode) and 191-194 µs (prefill), while `plan()` costs 47-63 µs. FA2/FA3 need 11-18 µs. The cause is the `torch.library.custom_op` dispatcher of torch 2.4. Our `FastRun` records the op's arguments once per plan and calls the underlying function directly. This brings launch time to **15 µs**, and the output is **bit-identical on all 22,290 FlashInfer measurements**.
4. **Simulated serving decode** (Llama-3.1-8B shapes, 32 layers, 1,974 steps with batch size 1-204):
   * Attention only, eager: our two techniques together make a step **1.62× faster** than SGLang's default FlashInfer path (11.4× at batch 1-4).
   * Full layer with the GEMMs, eager: **2.3%**. The GEMMs hide most of the host overhead for an 8B model.
   * CUDA graphs: the dispatcher alone gives **+2.4%** (attention only) and **+0.9%** (full layer), and **+11% / +3.3%** for batch 17-64. It is 2-3% *slower* on batch ≤ 16 attention-only steps.

## 1. Motivation (from Exp1)
Exp1 (`results/EXP1_REPORT.md`) found the following:
* FlashInfer wins on skewed batches.
* FA2/FA3 win on tiny batches and short sequences (1.1-1.4×).
* FA3 wins prefill at large batch with len ≥ 1024.
* FlashInfer's tensor-core decode beats its CUDA-core decode only at large batch with GQA.
* Eager FlashInfer calls cost ~200 µs of host time.

So the best kernel depends on the batch. FlashInfer's own scheduler (paper Sec. 3.3.1, Algorithm 1) balances work *inside* one kernel. Its tile-size heuristic (Sec. 3.2.2) picks a tile from the average query length and hardware limits. Neither chooses *which* kernel, which library, or which FlashInfer configuration should run a given batch. SGLang hard-codes one static choice per model (`use_tensor_cores = group ≥ 4`; prefill backend "auto" → FA3 template on sm90).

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
| decode_p16_graph | FI-CC-G, FI-TC-G (FlashInfer CUDA-core / tensor-core decode, page 16, wrapper in CUDA-graph mode = forced split-KV, padded grid, as SGLang runs it) | GPU time |
| decode_p16_eager | FI-CC, FI-TC (normal plan) | GPU time |
| decode_p256_graph / _eager | FI-CC[-G]-p256, FI-TC[-G]-p256, FA2-paged256, all on one shared page-256 (K, V) cache | GPU time |
| decode_all | FI-CC, FI-TC (page 16), FA2 and FA3 (contiguous padded cache), FA2-paged256 | GPU time |
| prefill_gpu | FI-R-FA2, FI-R-FA3 (FlashInfer ragged, FA2/FA3 template), FA2, FA3 varlen, all on the same ragged q/k/v | GPU time |
| prefill_eager | same | eager per-call time + plan/32 (stock FlashInfer run path) |
| prefill_eager_fast | same | same, with FastRun |

**Policies compared:**
* SGLang default
* each static kernel
* the best static kernel (picked on train)
* hand-written rules, written from Exp1 and the training heatmaps (`rules()`)
* a cost-sensitive CART tree: label = fastest kernel, weight = log(2nd best / best), depth chosen by 5-fold CV grouped by (batch, mean length), taking the smallest depth within 0.5% of the best CV regret
* a **guarded tree**: a leaf keeps its choice only if it beats the SGLang default by ≥ 1% on its training samples, otherwise it falls back to the default. This is the deployed model.
* a per-kernel log-linear cost model (ridge on the features → argmin; deployable)
* per-kernel gradient-boosted regressors (not µs-cheap; included for reference)
* the oracle

**Low-overhead launch path** (`fastpath.FastRun`): after each `plan()`, a dry run records the custom-op argument list without launching anything. Each layer then calls `CustomOpDef._init_fn(*args)`, substituting only q, k and v. The kernel and plan info are the same, and so are the outputs (checked with `torch.equal`). It is CUDA-graph safe and needs no change to FlashInfer.

## 3. Evaluation setup
* **Kernel grid** (`bench_grid.py`):
  * fp16, head dim 128, 32 query heads, MHA (32 KV heads) / GQA-4 (8) / GQA-8 (4).
  * GPU time is measured with CUDA events around one call, with L2 flushed and a sleep kernel (≥ 3× the measured launch time) queued in front so host latency cannot leak in. The median of 20 calls is used.
  * Cross-check: FI-CC at batch 1, length 128, MHA gives 10.5 µs, vs 10.6 µs with Exp1's profiler method.
  * Host timings: `plan_us`, `launch_us` (time until `run()` returns, GPU kept busy) and `eager_us` (20 back-to-back calls). These are measured with both the stock and the fast path.
  * Every candidate is checked against an fp32 reference before timing. Max abs error is 1.6e-3 for decode and 2.4e-3 for prefill, and no row failed.
* **Training set:**
  * batch sizes {1, 2, 4, 8, 16, 32, 64, 128, 256}
  * mean lengths {128 … 8192} for decode and {128 … 4096} for prefill (≤ 262k tokens)
  * length distributions constant / uniform (2 seeds) / skewed (Exp1's Zipf, 3 seeds); KV cache ≤ 6 GB
  * 1,092 decode and 900 prefill workloads
* **Held-out sets:**
  * (a) `test_unseen`: unseen batch sizes {3, 6, 12, 24, 48, 96, 192}, unseen mean lengths {192, 384, …, 6144}, seeds 100-101, all four distributions
  * (b) `test_lognormal`: training sizes with a log-normal length distribution (σ = 1.0, CV 1.31, ShareGPT-like heavy tail; our assumption, the ShareGPT file was not available), seeds 200-201. **No log-normal batch is in the training set.**
  * Together: 1,224 decode and 981 prefill workloads.
* **Data hygiene:**
  * One node (as07r3b28) had a host about 4.5× slower than the others: FA launch 79 µs vs 11-18 µs elsewhere. Its prefill-train data was discarded (`raw_bad/`), re-measured on other nodes, and the bench now sizes the sleep kernel to the launch time.
  * The full-grid run of the first smoke job is ignored.
  * CV tolerance sensitivity: with 0.1% instead of 0.5%, the trees get deeper. Held-out results change by at most about 0.4% for the decode and prefill regimes, except prefill_eager_fast, which goes from 0.995× to 1.005×. We kept 0.5%, which was chosen before looking at test results.
* **Simulated serving steps** (`sim_step.py`):
  * Llama-3.1-8B shapes: 32 layers, 32/8 heads, hidden 4096, MLP 14336.
  * Trace: Poisson arrivals with a rising-then-draining rate. Prompts are log-normal with mean 900 and outputs log-normal with mean 300, admitted under max batch 256 and a 262k-token KV budget. This gives 1,974 decode steps, batch 1-204, max context 8,363.
  * KV pages persist per request and come from a shuffled free list; layers cycle over 8 KV copies so small batches cannot stay resident in L2.
  * Every policy runs every step: sync → decision → one plan → 32 layers → sync.
  * Two layer variants: attention only, or a full layer (QKV GEMM, attention, O GEMM, gate/up GEMM, SiLU·mul, down GEMM).
  * Graph mode: one CUDA graph per (batch size, candidate) holding all 32 layers, captured before timing (as SGLang does at start-up); plan runs outside the graph every step.

## 4. Results

### 4.1 Host overhead and the fast path (`launch_overhead.csv`, `fig_launch_overhead.png`; medians over all grid rows)
| kernel | stock `run()` launch µs | FastRun launch µs | `plan()` µs |
|---|---|---|---|
| decode FI-CC / FI-CC-G | 184 / 184 | 14.8 / 14.8 | 55 / 63 |
| decode FI-TC / FI-TC-G | 232 / 234 | 15.0 / 15.3 | 47 / 54 |
| prefill FI-R-FA2 / FI-R-FA3 | 194 / 191 | 13.0 / 13.3 | 69 / **340** |
| decode FA2 / FA3 | 12.3 / 10.8 | - | - |
| prefill FA2 / FA3 | 18.3 / 17.2 | - | - |

FlashInfer's eager cost is per `run()`, so plan reuse across layers does **not** amortize it. FastRun brings FlashInfer to FA's level, with outputs bit-identical on 22,290 rows. Side finding: the FA3-template prefill `plan()` costs 340 µs, which is significant for eager prefill/extend with few layers.

Cost of the CUDA-graph-compatible plan, which forces split-KV (from `raw/decode_*`), as the geomean GPU-time ratio of graph mode to normal plan:
* FI-TC: **1.139× at batch 1**, 1.043× over all workloads
* FI-CC: 1.196× at batch 1, 1.078× overall

This is a hidden cost of FlashInfer's CUDA-graph compatibility (paper Sec. 3.3.1) at small batch. FlashInfer on page 256 is 2.2% faster than on page 16 (ratio 0.978).

### 4.2 Kernel-level dispatch on held-out workloads (`dispatch_eval.csv`, set = test_all; `fig_speedup_bars.png`, `fig_regret_cdf.png`)
GM = geometric-mean speedup over the SGLang default; "total" = ratio of summed time; regret = time / oracle time.

| regime | n | best static GM | hand rules GM | **guarded tree GM** | oracle GM | tree GM regret | tree p95 regret | tree worst slowdown vs default | tree total-time speedup |
|---|---|---|---|---|---|---|---|---|---|
| decode_p16_graph | 1224 | 0.987 | 0.980 | **1.014** | 1.021 | 1.006 | 1.049 | 1.083 | 1.015 |
| decode_p16_eager | 1224 | 0.991 | 1.009 | **1.018** | 1.029 | 1.011 | 1.059 | 1.165 | 1.007 |
| decode_p256_graph | 1224 | 0.988 | 0.927 | **1.035** | 1.044 | 1.008 | 1.040 | 1.604 | 1.003 |
| decode_p256_eager | 1224 | 0.991 | 0.978 | **1.015** | 1.023 | 1.008 | 1.051 | 1.150 | 1.012 |
| decode_all | 1109 | 0.990 | 1.018 | **1.053** | 1.065 | 1.011 | 1.061 | 1.229 | 1.014 |
| prefill_gpu | 981 | 1.000 | 1.005 | **1.027** | 1.038 | 1.011 | 1.071 | 1.120 | 1.022 |
| prefill_eager (stock FI) | 981 | 1.511 (FA3) | 1.620 | **1.626** | 1.656 | 1.018 | 1.126 | 1.361 | 1.039 |
| prefill_eager_fast | 981 | 1.000 | 1.025 | 0.995 | 1.051 | 1.057 | 1.296 | 1.841 | 0.998 |

The guarded tree's GM speedup on each held-out subset:

| regime | test_unseen (guarded / oracle) | test_lognormal (guarded / oracle) |
|---|---|---|
| decode_p16_graph | 1.011 / 1.018 | 1.022 / 1.028 |
| decode_p256_graph | 1.028 / 1.036 | 1.052 / 1.064 |
| decode_all | 1.048 / 1.060 | 1.068 / 1.079 |
| prefill_gpu | 1.034 / 1.044 | 1.010 / 1.025 |

**Reading the results**
* The tree captures 62-95% of the oracle headroom in geomean on 7 of 8 regimes. It is within 2% of the oracle on 83-89% of workloads in the decode regimes, against 44-77% for the SGLang default.
* It generalizes to the unseen log-normal distribution; gains there are larger than on test_unseen.
* The static "best" kernel is never better than SGLang's default rule. Per-batch choice is what gives the gain.
* The learned tree beats our hand-written rules in 7 of 8 regimes. The hand rules even lose to the default on decode_p256_graph (0.927), because choosing between FA2-paged and FlashInfer is not obvious by hand.
* The log-linear cost model is worse than the tree in 7 of 8 regimes (0.989-1.037 on decode) and has much worse worst cases (up to 2.3× slowdown). GBT is no better than the tree, except on prefill_eager_fast (1.028).
* **Time-weighted gains are smaller** (1.003-1.022) than the geomean gains. Most of the headroom is in small or medium batches (GQA at batch 1-8, where FA3 or FlashInfer CUDA-core beats tensor-core decode by 1.1-1.4×, and GQA-8 at batch 48-128 with skew, where CUDA-core wins by up to 1.3×). Large batches, which dominate summed time, are already served well by the default.
* **Failures:**
  * prefill_eager_fast: CV picked a depth-1 tree that underfits and is worse than the default on held-out data (0.995); the log-linear model (1.025) would have been the better deployment there.
  * Worst cases: one decode_p256_graph workload is 1.60× slower than the default, and prefill_eager_fast reaches 1.84×. The guard does not remove all of these.
* Learned trees are small and interpretable (`improve_adaptive/models.json`). For example, decode_p16_graph says: use FI-CC-G instead of FI-TC-G for GQA when the batch does not fill the GPU (batch × KV heads ≲ 5.5 × 132) and lengths are skewed (CV > 0.2), or when max length ≤ 360. Otherwise keep the default.

### 4.3 Simulated serving decode steps (`sim_table_*.csv`, `fig_sim_*.png`; mean step latency in ms, 1,974 steps)
Page-16 pool (what SGLang uses), Llama-3.1-8B (GQA-4, so the SGLang default is tensor-core decode):

| policy | attn-only, all steps | attn-only, batch 1-4 | attn-only, batch 17-64 | full layer, all | full layer, batch 17-64 |
|---|---|---|---|---|---|
| E: FI-TC stock (SGLang default, eager) | 9.556 | 7.678 | 7.834 | 17.315 | 15.736 |
| E: FI-TC + FastRun | 6.037 | 0.748 | 4.698 | 17.068 | 15.523 |
| **E: Adaptive + FastRun** | **5.884 (1.62×)** | **0.674 (11.4×)** | **4.307 (1.82×)** | **16.918 (1.023×)** | **15.129 (1.040×)** |
| G: FI-TC-G (SGLang default, CUDA graph) | 6.017 | 0.628 | 4.665 | 16.730 | 15.112 |
| G: FI-CC-G | 6.561 | 0.873 | 4.218 | 17.255 | 14.667 |
| **G: Adaptive** | **5.877 (1.024×)** | 0.641 (0.98×) | **4.201 (1.110×)** | **16.573 (1.009×)** | **14.629 (1.033×)** |

Page-256 shared pool, where the dispatcher can also pick FA2-paged:
* attention-only eager: 9.390 → 5.862 (1.60×)
* full-layer eager: 17.264 → 16.904 (1.021×)
* attention-only graph: 5.944 → 5.915 (1.005×)
* full-layer graph: 16.640 → 16.621 (1.001×)

Dispatcher time inside the loop (sync → decision): 7.3-10.0 µs median, ≤ 18.7 µs p99 (`*|disp_us` columns). In a hot loop: 1.3 / 2.7 / 7.2 µs at batch 3 / 48 / 204 (sim logs).

**Reading the simulation**
* In eager mode the fast path is what matters. FlashInfer's 180-230 µs per call makes attention-only steps host-bound up to batch ~64.
* With the GEMMs of an 8B model, the GPU is busy long enough (about 0.3 ms per layer) that host overhead mostly overlaps. The end-to-end eager gain drops to 1.4% (fast path) + 0.9% (dispatch). Smaller models or fewer GEMM FLOPs per layer would show more.
* Under CUDA graphs the dispatcher is a modest net win, concentrated at batch 17-128. It loses 2-3% at batch ≤ 16, where its kernel-level model, trained with L2 flushed and random lengths, picks FI-CC-G while FI-TC-G is faster in this trace. That is a model-transfer error.

## 5. Limitations
* This is a **dispatch layer, not a new kernel**. Its ceiling is the oracle over existing kernels. On H100 with SGLang's GQA heuristic, that ceiling is only 2-7% in geomean (1.6-2.2% time-weighted) for decode, and 4% for prefill GPU time.
* Cross-library decode dispatch (`decode_all`) assumes the KV cache is available in each library's preferred layout, which a real engine does not have. FA3 at commit c1d146c has no paged KV. FA2 needs pages of ≥ 256 tokens. The layout-compatible pools are the realistic ones and have less headroom.
* Training and test use the same GPU type, fp16, head dim 128, and 32 query heads. Retraining for a new GPU or model takes about 20 GPU-minutes on 8 GPUs (grid) plus about 1 minute of CPU (trees).
* The simulation is not a serving engine. There is no sampling, no prefill interleaving, weights are shared across layers, and we used no real ShareGPT data. The SGLang integration (stretch goal) was not attempted because `env/sglang/READY` did not exist.
* Kernel times are L2-flushed. In real serving some KV may be L2-resident, which partly explains the sim/model mismatch at small batch.
* The FastRun approach depends on FlashInfer 0.2.0 internals (`_cached_module`, `CustomOpDef._init_fn`). Later FlashInfer versions removed the torch custom-op layer for similar reasons.

## 6. Novelty vs the paper
FlashInfer balances work *inside* its own kernel: Algorithm 1 (a Stream-K-like work split) plus a tile-size heuristic based on query length and hardware limits. The engine still picks one backend and configuration statically. Our layer sits above that and chooses, **per batch at plan time**:
* the library (FlashInfer vs FA2/FA3)
* the FlashInfer decode variant (CUDA-core vs tensor-core)
* the prefill template (FA2 vs FA3)

It uses a learned, guarded model with µs overhead and explicitly accounts for graph-mode plans and host overhead. The closest related work is FlashDecoding++'s heuristic dataflow selection for GEMMs. Our evaluation also exposed and fixed an eager host-overhead bottleneck (FastRun) and quantified the hidden cost of FlashInfer's graph-compatible plan at small batch (up to 1.14-1.20×).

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
* `results/adaptive/sim_*.csv`, `sim_table_*.csv`: simulation (`sim_v1/` and `sim_v2_sharedkv/` on the cluster are superseded runs: earlier trace, and KV shared across layers)
* Figures:
  * `fig_best_<regime>.png`: best-kernel heatmaps, training grid, annotated with speedup over the SGLang default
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
# training + evaluation (CPU only; we ran it on a laptop with scikit-learn 1.x, pandas, numpy)
python improve_adaptive/train_dispatch.py --raw results/adaptive/raw --out results/adaptive --models improve_adaptive/models.json
# simulated serving steps (needs models.json)
for p in p16 p256; do for g in 0 1; do sbatch -J B_sim_${p}_g$g improve_adaptive/sim.sbatch --pool $p --gemm $g --steps 2000 \
  --out results/adaptive/sim_${p}_$([ $g = 1 ] && echo model || echo attn).csv; done; done
python improve_adaptive/plot_adaptive.py --res results/adaptive
```
Each grid shard takes 4-25 min on one H100, and each simulation 5-8 min.

## Running log
- 2026-12-10 20:45 Read Exp1 report/code. Wrote improve_adaptive/bench_grid.py (CUDA-event GPU timing with L2 flush + sleep kernel to hide launch latency; plan/launch/eager host timing; fp32 reference check for every candidate).
- 20:55 Smoke test: event timing agrees with Exp1 profiler timing (FI-CC bs1 L128 MHA 10.5 us vs 10.6 us in sweep csv). Found that FlashInfer 0.2.0 run() costs 180-260 us host time per call, while plan() costs only 45-65 us -> the eager overhead is in run(), not plan(). Root cause: torch.library.custom_op dispatch in torch 2.4 (flashinfer/utils.py register_custom_op).
- 21:00 Wrote improve_adaptive/fastpath.py (FastRun: record the custom-op argument list once per plan and call the underlying function directly). Launch time 180-260 us -> 13-16 us; outputs bit-identical (torch.equal) on all 432 FI smoke rows.
- 21:05 Submitted training grid (decode 4 shards, prefill 2 shards), held-out test grid (unseen batch sizes/lengths/seeds + lognormal), lognormal-on-train-sizes grid. Wrote sim_step.py (serving-trace decode steps, Llama-3.1-8B shapes) and train_dispatch.py.
- 21:20 Prefill training shards ran on node as07r3b28 whose host was ~4.5x slower (FA launch 79 us vs 11-18 us elsewhere; FI launch ~890 us > the 0.75 ms sleep, so GPU idle time leaked into gpu_us). Data moved to raw_bad/, bench_grid now sizes the sleep kernel to 3x the measured launch time, reran prefill train with --exclude=as07r3b28. All decode files were from healthy nodes (FA launch median 10.7-12.2 us).
- 21:35 Decode models trained (train_dispatch.py). Held-out decode results: oracle headroom over SGLang default is small (geomean 1.02-1.07x), the CV-selected tree gets most of it. Added a guarded-tree variant (leaves fall back to the SGLang default unless they beat it by >=1% on train). Launched sim_step.py (p16/p256 pools, attention-only and full-layer).
- 23:00 Final prefill data clean (FA launch 17-18 us on all prefill files). Retrained all regimes; sims rerun with a balanced trace (v2) and then with 8 KV copies across layers (v3, final) after noticing that attention-only small batches kept their KV in L2 across layers in v2.
- 00:10 Figures and this summary written; everything copied to the cluster.

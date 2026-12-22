# Extension: composable formats (cascade attention) on agent-style shared-prefix workloads

CS58010 Group 2. Run on MareNostrum 5 ACC (1x H100 64 GB HBM2e per job), 10 Dec 2026.
Code: `agent_workload/`. Raw data: `results/agent/grid*.csv`. All tables: `results/agent/tables.md`. Figures: `results/agent/figures/`.
Every number below comes from these files.

## 0. Summary

1. **Benchmark.** We built a generator for agent-style decode batches. The KV caches of a batch form a prefix forest: a system prompt with tool descriptions, per-agent/task context, branch points for parallel tool calls or tree-of-thought, and a unique suffix per request. We swept the shared/unique ratio, tree depth and branching, batch size, unique-length skew and head configuration (998 distinct workloads; the 260 held-out traces were measured in two jobs, so there are 1,270 measured configurations and 15,915 kernel measurements). All 15,915 measurements passed the check against an fp32 reference (all requests up to batch 32, up to 26 sampled requests above; max abs error 9.3e-4).
2. **The stock FlashInfer 0.2.0 cascade wrapper is slower than no cascade on H100 for GQA.** `MultiLevelCascadeAttentionWrapper` builds every level from `BatchPrefillWithPagedKVCacheWrapper(backend="auto")`. On H100, "auto" picks the FA3 template, which is slow for the 1-token unique (decode) level, and it re-runs a page-index conversion kernel on every call. Geometric mean over 910 decode configurations: **0.57x** of flat decode (GQA-4 0.45x, GQA-8 0.29x, MHA 1.06x). Forcing the FA2 template on every level, an ablation that changes one attribute, recovers most of this: 1.06x overall (GQA-4 1.00x, GQA-8 0.77x, MHA 1.23x).
3. **Improvement 2a: a fused cascade (our implementation).** It uses one multi-query prefill launch for *all* materialized tree nodes of all levels, one flat decode launch for the rest (the page list just concatenates page ids, so no data moves), and one Triton kernel that merges a variable number of attention states. The kernel count stays the same for any tree depth. At the same plan (GQA-4, r = 0.9, better of the two decode kernels) it is **1.07/1.14/1.19/1.24x** faster than FlashInfer's multi-level wrapper with the FA2 template at depth 1/2/3/4, and 2.3-2.6x faster than the stock wrapper (Table 3). Over all 912 decode configurations it is at 1.09x of flat decode (GQA-4 1.04x, GQA-8 0.77x, MHA 1.28x), against 1.06x for the FA2-forced wrapper.
   The largest gains belong to the composable format, not to the fused path. One 16k-token prefix shared by 256 requests (r = 0.99, depth 1) runs 7.1x (GQA-4) and 14.2x (MHA) faster than the best flat decode with our path. FlashInfer's wrapper with the FA2 template reaches 6.9x and 14.2x there, and the stock wrapper 4.2x and 12.7x.
4. **When composable formats pay off.** The flat paged format already shares prefix *memory*, and repeated prefix reads are cheap. Our cost model prices a repeated read at 0.08-0.09 us/MB with the tensor-core kernel (0.09-0.13 with CUDA cores) against 0.65 us/MB for a first read from HBM. This is consistent with hits in the 50 MB L2; no hardware counters were read. Cascade therefore only wins when the flat plan's *redundant* KV reads are large: about **>= 100-300 MB per layer** (Fig. `regime_map.png`). Our cascade wins in 0 of 235 configurations below 100 MB, in 44 of 168 between 100 and 300 MB, and in 426 of 509 above 300 MB. Small groups, short prefixes, small batches, long appends (qo=128) and the paper's parallel-generation setting with short prompts all fall below this line. Below 100 MB, "always cascade" runs at 0.75x of flat on average (0.53x in the worst case).
5. **Improvement 2b: a workload-statistics plan selector.** A 9-parameter linear cost model (fit with NNLS) chooses the plan per decode step: flat, or cascade with node subset M, and the CUDA-core or tensor-core kernel for the rest. Each node is decided in closed form: sharing node v saves time iff `n_v >= 3` (tc) or `n_v >= 2` (cc), and the cascade plan is used iff the summed gain beats about 12-13 us of fixed overhead. On **260 held-out random agent traces** (the selector ran online and its plan was measured), GQA-4 gets **1.08x** geo-mean over the flat TC decode (1.06x over the better flat kernel per trace) with **6.7% regret** to the oracle. Always-flat (TC) has 15.3% regret, always-cascade (ours) 21.7%, the FA2-forced wrapper 18.8% with two levels and 38.9% with all levels, and the stock wrapper 179%. MHA gets **1.26x** (1.18x over the better flat kernel) with 3.9% regret. The Python selector takes a median 232 us per decision, which these kernel-level numbers exclude (Sec. 3.7). A model fit *only* on the synthetic grids does almost as well (1.07x, 7.7% regret), so the rule transfers to tree shapes that were not in the fit.

## 1. Motivation and difference from the paper

The paper evaluates composable formats in two places:
* End to end, only for MLC-Engine parallel generation (n samples, ShareGPT, request rate 16, Fig. 10). It reports ITL gains of 1-17% for 4 <= n <= 32. At n = 1 there are losses of 10% (8B) and 19% (70B), at n = 2 a gain of 16% (8B) and a loss of 2% (70B), and at n = 64 almost no change (-2% / +1%).
* At kernel level, only for a single shared prefix with a 128-token suffix (Appendix G.2, Table 5: prefix 1024/8192/32768, batch 16/64). The composable format is 1.03-1.5x faster at 1024 tokens and up to 16x faster at 32768 tokens and batch 64. The paper concludes that long prefixes and large batches benefit, and that the gain often does not carry over end to end because real shared prefixes are shorter.

Agents produce different batches: long shared system prompts and tool descriptions, multi-turn histories, and branching. The paper does not cover trees, varying shared ratios or head configurations, and it gives no quantitative break-even or rule for choosing between a single and a composable format. We map these regions at kernel level and turn the map into a selector.

Novelty compared with the paper:
* An agent-workload generator and a systematic map over ratio, depth, branching, batch, skew and heads.
* A diagnosis of a performance problem in the released cascade wrapper on Hopper (the auto backend picks the FA3 template), with an ablation that forces the FA2 template.
* A depth-independent fused cascade that uses FlashInfer's own kernels plus about 40 lines of Triton. It also shares any subset of nodes without extra launches, whereas the level-based wrapper needs one launch per level that covers every request.
* A validated, interpretable cost model and selection rule, with regret measured on held-out traces.

## 2. Setup

| | |
|---|---|
| GPU | NVIDIA H100 64 GB HBM2e (MN5 ACC), 1 GPU per job, 132 SMs, 50 MB L2 |
| Software | CUDA 12.4, PyTorch 2.4.0, Triton 3.0.0, FlashInfer 0.2.0.post1 (AOT), FA2 2.6.3, FA3 (hopper, c1d146c), env `env/fi` |
| Heads | GQA-4: 32 q / 8 kv (Llama-3.1-8B); MHA: 32/32; GQA-8 (16 q / 2 kv per GPU = Llama-3.1-70B at TP=4, the paper's 70B setting); head dim 128, fp16. KV per token, layer and GPU: 4 KB (GQA-4), 16 KB (MHA), 1 KB (GQA-8) |
| KV layout | paged, page size 16, NHD, page ids randomly permuted. Shared node lengths are rounded to multiples of 16 so that a node's pages can be shared (real engines round or copy-on-write the partial page). Unique suffix lengths are arbitrary |
| Timing | Same method as Exp1: GPU kernel time from torch.profiler, summed over every kernel of one attention call, L2 flushed before each call, mean of 20 calls (`kernel_us`). Also recorded per row: CUDA-graph replay time with flush (`graph_us`), eager wall time (`eager_us`), host `plan()` time (`plan_us`) |
| Correctness | Every variant of every configuration is compared with an fp32 attention reference before timing (all requests if bs <= 32, else up to 26 sampled requests). Tolerance 2e-2; observed max 9.3e-4 over all 15,915 rows |

### 2.1 Workload generator (`agent_workload/workload.py`)
* `regular_tree(level_lens, fanouts, suffix_mean, suffix_dist)`: the controlled grids. `ratio_tree(T, r, bs, depth, branching)`: every request has on average T context tokens, a fraction r of them shared and spread equally over `depth` shared levels, with fan-out `branching` per level. A forest of G prompts with n samples each (the paper's parallel generation) is `level_lens=[0,P], fanouts=[G,n]`.
* Unique-suffix lengths in the grids: constant or skewed. "Skewed" is the same truncated power law as Exp1 (`gen_lengths`, CV about 2).
* `agent_trace(seed)`: random irregular batches. A log-uniform batch cap of 4-256. 1-3 applications, each with a system+tools prompt of 256-12k tokens (15% have none). Up to 24 tasks with 64-4k tokens of private context. Each task is either a linear conversation or a branching step with 2-16 branches, sometimes branching again (2-4 sub-branches of 16-1k tokens). Unique suffixes are log-normal with median 32-1024 and sigma 0.2-1.5. Requests are in DFS order, so every node's descendants are a contiguous range.

### 2.2 Variants (`agent_workload/variants.py`)
| name | what it is |
|---|---|
| `FA3-padded` | FA3 `flash_attn_with_kvcache`, contiguous padded cache, prefix **duplicated** per request |
| `FA2-paged` | FA2 paged (block 256); a block is shared through the block table iff its token source is identical (vLLM-style prefix caching) |
| `FI-flat-cc/tc` | FlashInfer single-format paged decode (CUDA-core / tensor-core). Prefix pages are referenced by every request (shared memory, but every request reads them) |
| `FI-flatdup-cc` | Same, but every request gets a private physical copy of the prefix pages (isolates the L2 effect) |
| `FI-ML-k` | Stock `MultiLevelCascadeAttentionWrapper`, k levels: all tree levels (`k = depth+1`) or roots only (`k = 2`). Requests without a node at some level get one of their own pages there, so every level covers all queries |
| `FI-ML-k-fa2` | Same wrapper with the FA2 template forced on every level (ablation) |
| `OURS-all-{fa2,fa3}-{cc,tc}` | Our fused cascade with every node materialized: prefill template for the shared launch, decode kernel for the rest |
| `OURS-levS`, `OURS-tauX` | Our fused cascade with a node subset: tree levels in S, or nodes with `(n_v-1)*L_v >= X` tokens |
| `SEL-*` | Plan chosen online by the cost-model selector |

The fused cascade (`build_fused`, `fused_arrays`) runs these kernels:
* **q gather.** A Triton row gather; it is skipped when the node query ranges are already the identity.
* **One `BatchPrefillWithPagedKVCacheWrapper` call.** Each materialized node v is one "request": its queries are all requests below v, and its KV is v's pages (non-causal). FlashInfer's load balancer sees the nodes of all levels at once.
* **One decode call.** Each request reads the concatenated page list of its non-materialized ancestors plus its suffix. No KV data is moved.
* **One Triton merge kernel.** For each query it merges its decode state with a variable number of node states, using the LSE composition (base-2 LSE, probed at startup).

In total there are 3-6 kernels, independent of depth. The stock wrapper needs 2-3 kernels per level.

## 3. Results

### 3.1 Why the stock cascade wrapper loses (per-kernel breakdown, `diag_breakdown.csv`)

Kernel time in us, GQA-4, mean context 4096:

| config | flat-cc | flat-tc | FI-ML stock (=fa3) | FI-ML fa2 | ours fa2-cc |
|---|---|---|---|---|---|
| r=0.5, bs 256, depth 1 | 1613.7 | 1473.1 | **5766.8** | 1455.5 | 1456.4 |
| r=0.9, bs 256, depth 1 | 1253.9 | 634.0 | 1086.1 | 385.3 | 385.7 |
| r=0.99, bs 64, depth 1 | 320.3 | 128.2 | 128.0 | 55.5 | 52.2 |
| r=0.9, bs 64, depth 3 (b=4) | 459.5 | 237.0 | 382.0 (4 levels) | 262.7 | **190.9** |
| T=16384, r=0.95, bs 64 | 1516.6 | 708.1 | 663.3 | 298.2 | 246.3 |

The stock wrapper runs the FA3 Hopper template (`PrefillWithKVCacheKernel`) for the 1-token unique level. At r=0.5 and bs 256 this makes the wrapper 4.0x slower than with the FA2 template. It also runs `BlockSparseIndicesToVectorSparseOffsets` on every call (10-226 us). Forcing FA2 removes both problems, so the recovery from 0.57x to 1.06x belongs to the template choice. For depth-1 trees, our fused plan and the FA2-forced wrapper are then nearly equal. For deeper trees ours is faster because it uses one launch for all levels and a decode kernel for the unique part.

### 3.2 Map 1: shared ratio x batch size (grid A, depth 1)
![](figures/heat_ratio_bs_T4096_skewed.png)
(More panels: `heat_ratio_bs_T{1024,4096,16384}_{constant,skewed}.png`.)

* **Cascade wins** when both the shared ratio and the batch are large. With GQA-4, T=4096 and skewed lengths, our plan is 1.3-1.6x faster at r = 0.9 and bs >= 32, 1.5-2.4x at r = 0.95, and **2.6-4.1x** at r = 0.99 and bs >= 64. MHA reaches 10.1x (r=0.99, bs 256, T=4096) and 14.2x (T=16384). The KV per token is 4x larger with MHA, so each saved re-read is worth more. At depth 1 these gains come from the format: the FA2-forced wrapper is within 3% of our path at the T=16384 maxima (GQA-4 6.9x vs 7.1x, MHA 14.2x for both).
* **Cascade loses** with GQA-4 and T=4096 at batch 4-8 for every ratio (0.74-0.98x; MHA 0.89-1.04x). With T=1024 it falls to 0.56x. The fused plan's fixed cost (2 extra kernels plus merge, about 12 us) dominates there. At r <= 0.5 and batch >= 32 it is neutral: 0.95-1.05x in CUDA-graph replay. The 1.23x and 1.30x cells at bs 64 in the skewed kernel-time heat map come from slow profiler runs of the flat CUDA-core kernel; graph replay gives 0.97x and 0.99x for them.
* **Cheap re-reads explain why flat is a strong baseline** (Table 2, `tables.md` T2). At bs 64, r 0.99, constant lengths, the CUDA-core kernel takes 714.3 us with *duplicated* prefix pages and 339.2 us with shared pages (2.1x). The tensor-core kernel takes 710.7 us when nothing is shared (r = 0) and 131.5 us at r = 0.99; it was not measured with duplicated pages. FA3 on a padded cache takes 709.7 us and our cascade 49.2 us. Sharing pages in the flat format already removes most of the cost of the redundancy, which is consistent with L2 hits. Cascade removes what is left, by reading the prefix once into shared memory instead of once per request.
* **Skew** (T6b): the cascade gain barely depends on the unique-length skew. GQA-4 T=4096: 1.17x constant vs 1.18x skewed. Skew matters for the flat kernels instead. FlashInfer flat beats FA2-paged by 1.28x on constant lengths and 1.50x on skewed lengths, the load-balancing effect from Exp1.

### 3.3 Map 2: depth x branching (grid B, bs 64/256, T=4096)
![](figures/heat_depth_branch_bs256_GQA4.png)

* At r = 0.9, GQA-4, bs 256: ours is 1.56-1.80x faster than flat for depths 1-3 with branching <= 4. At depth 4 with b=4 it is 1.25-1.33x. The stock wrapper is 0.28-0.62x (always slower than flat). The FA2-forced wrapper (best number of levels) is 0.99-1.65x, and gets worse with depth.
* The gain shrinks when the branching makes the deepest groups tiny (b=16, depth 3: only one request per deepest node). There our plan is 1.00-1.02x and the best node subset 1.01-1.04x. The stock wrapper is at 0.28x because it pays a full launch per level.
* **Depth effect, at the same plan (all levels materialized)** (T3, GQA-4, r=0.9): ours vs the FA2-forced multi-level wrapper is 1.07x at depth 1, 1.14x at depth 2, 1.19x at depth 3, 1.24x at depth 4. Ours is the better of its cc and tc variants here; with the cc kernel fixed the ratios are 1.02/1.09/1.14/1.19x, so the depth-1 gain is kernel choice. CUDA-graph replay gives 1.09/1.15/1.20/1.25x. Against the stock wrapper it is 2.3-2.6x (3.2-3.3x at r=0.5). With MHA the gains are smaller (1.02-1.07x vs FA2-forced, 1.17-1.37x vs stock).
* At r = 0.5, cascade is neutral (0.98-1.04x) at every depth.

### 3.4 The paper's parallel-generation setting at kernel level (grid C)
![](figures/pargen_selected.png)

G prompts with n samples each, suffix mean 256 (T4). With GQA-4 and batch 64, our cascade gives 1.20/1.46/1.65/1.82x at n = 8/16/32/64 for 4096-token prompts, and 1.05-1.20x for 1024-token prompts at n >= 8. With ShareGPT-like 256-token prompts it *loses* (0.80-0.89x for always-cascade). At batch 16 it wins only at P=4096 with n=16 (1.09x). GQA-8 (70B TP-4 shapes, 2 KV heads/GPU, 1 KB of KV per token) almost never wins (0.55-1.17x, above 1.0x in 3 of 36 configurations): the prefix is too small in bytes. In these cases the cost model correctly picks a flat plan. At P=256, bs 64, however, it picks the tensor-core flat kernel where the CUDA-core kernel is 14-24% faster (sel_x 0.76-0.86x). This is the same cc/tc weakness seen in Sec. 3.6.

The losses for short prompts are consistent with the paper's remark in Appendix G.2 that short real-world prefixes limit the benefit: the redundant reads stay below the break-even line. They do not reproduce the ITL gains of 14-17% that the paper reports at n=4 on ShareGPT. The engine, FlashInfer version, GPU bandwidth and single-format baseline differ, and MLC-Engine was not run.

### 3.5 Regime map and the derived rule
![](figures/regime_map.png)

The x-axis, the flat plan's redundant KV reads per layer `sum_v (n_v-1) * L_v * bytes_per_token`, separates wins from losses well: our cascade wins in 0 of 235 configurations below 100 MB per layer, in 44 of 168 between 100 and 300 MB, and in 426 of 509 above 300 MB. The right panel shows that the cost-model selector removes most of the losing region.

**Cost model** (`costmodel.py`, coefficients `costmodel_coefficients.csv`). It is fit separately per decode kernel (cc/tc) with NNLS on relative error, on 3,623 training plan measurements (grids A/B/C plus 100 training traces). Fitted values (tc):
* constant 12.3 us (flat) / 24.7 us (cascade);
* distinct KV reads 0.645 us/MB (1.55 TB/s, about our measured 1.48 TB/s copy bandwidth);
* *redundant* re-reads 0.081 us/MB for nodes up to 25 MB and 0.093 us/MB above (11-12 TB/s effective, far above HBM bandwidth and consistent with L2 hits). The cc values are 0.134 and 0.093 us/MB;
* shared-launch KV 0.734 us/MB;
* shared-launch tensor-core work 2261 us per TFLOP (442 TFLOP/s effective);
* 0.028 us per merged state;
* 0.137 us per request.

Accuracy: test MAPE 10.2% (median 7.6%) on held-out traces. The cc kernel is fitted less well at high sharing: for GQA-4 at r = 0.99 the measured re-read price is about 0.30 us/MB, so the model underpredicts those cells by about half. The grids-only model gets 11.7% (`costmodel_fit.png`).

**Practical rule** (exact consequence of the model; `rule.py`, `rule_thresholds.txt`):
* Per-node decision: share tree node v iff its gain is positive. For GQA-4 with the tc kernel the gain is `(0.0715 * n_v - 0.170) us per MB of node KV - 0.028 us * n_v` for nodes up to 25 MB and `(0.0841 * n_v - 0.182) us per MB - 0.028 us * n_v` above. With cc it is `(0.1255 * n_v - 0.165)` and `(0.0846 * n_v - 0.124) us per MB`, both minus `0.009 us * n_v`. Apart from very short nodes, this means **n_v >= 3 with the tc decode kernel and n_v >= 2 with cc**.
* Plan decision: use the cascade plan only if the summed gain beats the **fixed cost** of the extra kernels, 12.4 us (tc) or 13.0 us (cc).
* Break-even length of a single shared node, i.e. the smallest page-aligned L_v with gain >= fixed cost:

| decode kernel | heads | n_v = 4 | n_v = 16 | n_v = 64 |
|---|---|---|---|---|
| tc | GQA-4 | 19,808 | 3,232 | 800 |
| tc | MHA | 4,224 | 736 | 192 |
| tc | GQA-8 | 103,456 | 15,120 | 3,632 |
| cc | GQA-4 | 14,816 | 1,744 | 432 |
| cc | MHA | 3,328 | 416 | 112 |
| cc | GQA-8 | 69,888 | 7,488 | 1,808 |

* For GQA-4 with tc these lengths equal 199-243 MB of redundant reads per layer, inside the 100-300 MB band of the regime map. MHA needs 4-5x fewer tokens and GQA-8 about 5x more.
* The per-node decision needs only (n_v, L_v), which a radix-tree cache already stores, and takes O(#nodes). The choice between cc and tc also uses the batch size and the total unique length.
* `rule_thresholds_grids.txt` gives the same thresholds for the model fitted only on the synthetic grids (GQA-4, tc: 16,704 / 3,104 / 704 tokens).

### 3.6 Selector evaluation on held-out agent traces (`selector_eval.csv`, `selector_summary.csv`)
![](figures/selector_policies.png) ![](figures/selector_regret_cdf.png)

Held-out set: 200 GQA-4 traces (seeds 100-299) and 60 MHA traces (seeds 300-359), never used for fitting. The selector decided online inside the benchmark job and its plan was measured next to the baselines in the same process. The wrapper with all levels was not measured for one trace of each kind, so its rows average 199 and 59 traces. Oracle = fastest of every variant measured for that trace: this run plus the exploration run with all threshold plans and FA3 templates.

| heads | policy | speedup vs flat-tc | vs best flat (cc/tc oracle) | worst case vs best flat | regret (geo-mean) | regret p90 | within 5% of oracle |
|---|---|---|---|---|---|---|---|
| GQA-4 | flat-cc | 0.75 | 0.73 | 0.22 | 53.4% | 236% | 34% |
| GQA-4 | flat-tc | 1.00 | 0.98 | 0.77 | 15.3% | 57.8% | 46% |
| GQA-4 | FA best (FA3-padded / FA2-paged) | 0.71 | 0.69 | 0.51 | 62.2% | 152% | 0% |
| GQA-4 | FI cascade stock (deepest) | 0.41 | 0.40 | 0.24 | 179.2% | 249% | 0% |
| GQA-4 | FI cascade FA2 (deepest) | 0.83 | 0.81 | 0.38 | 38.9% | 90.6% | 6% |
| GQA-4 | FI cascade FA2 (2 levels, roots only) | 0.97 | 0.95 | 0.57 | 18.8% | 45.9% | 21% |
| GQA-4 | ours, all nodes (fa2-cc) | 0.95 | 0.93 | 0.51 | 21.7% | 57.1% | 24% |
| GQA-4 | **selector, grids-only model** | **1.07** | 1.05 | 0.76 | 7.7% | 16.8% | 56% |
| GQA-4 | **selector, grids+traces model** | **1.08** | 1.06 | 0.66 | **6.7%** | 17.5% | **62%** |
| MHA | flat-cc | 1.01 | 0.95 | 0.67 | 29.5% | 101% | 33% |
| MHA | flat-tc | 1.00 | 0.94 | 0.76 | 31.1% | 108% | 30% |
| MHA | FA best (FA3-padded / FA2-paged) | 0.68 | 0.64 | 0.41 | 91.9% | 204% | 5% |
| MHA | FI cascade stock (deepest) | 0.97 | 0.91 | 0.50 | 34.7% | 61.8% | 0% |
| MHA | FI cascade FA2 (deepest) | 1.11 | 1.04 | 0.51 | 17.8% | 33.1% | 17% |
| MHA | FI cascade FA2 (2 levels, roots only) | 1.19 | 1.11 | 0.65 | 10.1% | 28.7% | 51% |
| MHA | ours, all nodes (fa2-cc) | 1.23 | 1.15 | 0.67 | 6.3% | 24.1% | 73% |
| MHA | **selector (both models)** | **1.26** | 1.18 | 0.77 | **3.9-4.0%** | 10.4-10.7% | 72-75% |

"Deepest" is the wrapper with the most levels that could be built for the trace. The 2-level rows cover 199 GQA-4 and 59 MHA traces; one trace per head type has no wrapper.

The selector chose flat in 43% of the traces and cascade in the rest. Where it chose cascade the gain over flat-tc is 1.16x (GQA-4, 101 traces) and 1.34x (MHA, 47 traces). On the other traces it stays at 1.01x. For the decode kernel it chose CUDA-core in 161 traces and tensor-core in 99. Its remaining mistakes come mainly from the CUDA-core vs tensor-core choice at large batch. The linear model underestimates the CUDA-core kernel at bs > 96 by 14-29% (`model_eval.csv`). The worst trace (seed 222, bs 252) chose cc and ran at 0.66x of flat-tc. A roofline-style max model did not fix this in cross-validation (3.5% vs 3.8% regret on training folds), so we kept the simpler linear model.

### 3.7 Host overhead (T5)
Per call, `plan()` takes: flat about 105 us, our fused plan about 255 us (two FlashInfer plans plus index copies), and the stock multi-level wrapper 570-1260 us (one prefill plan per level). We model one plan per decode step amortized over 32 layers (Llama-3.1-8B). Always-cascade on grid A then goes from 1.16x to 1.10x (GQA-4) and from 1.35x to 1.31x (MHA). The selector on the held-out traces goes from 1.08x to 1.05x (GQA-4) and from 1.26x to 1.23x (MHA). The stock wrapper's per-step speed is 0.27-1.05x of flat.

These numbers exclude the decision itself. The Python selector takes a median 232 us per decision (maximum 620 us), once per decode step. With this time included, GQA-4 falls to 0.95x of flat-tc and MHA to 1.18x. The selector must be vectorized or its decision reused between steps before it pays off for GQA-4.

In eager mode every FlashInfer call carries about 200-500 us of Python overhead (`eager_us`), so as in Exp1 all of this requires CUDA graphs. CUDA-graph replay confirms the ranking: the geo-mean speedup over flat for all decode configurations is ours 1.05x by graph time vs 1.09x by kernel time, stock wrapper 0.55x vs 0.57x. Graph time is slightly lower for ours because the gaps between our 3-6 kernels are included.

### 3.8 Append / multi-turn prefill (grid P, T6)
With 16 new tokens per request (a short user turn), cascade wins only at bs 64 with r >= 0.9: 1.15-1.42x. With 128 new tokens, flat prefill (FA3 template) is always best, and the best all-nodes cascade is 0.68-1.02x (at most +2%). The per-request queries already reuse each KV tile 128 x 4 times, so sharing the prefix across requests adds little arithmetic intensity and only costs extra kernels. Composable formats are therefore a decode / short-append optimization.

## 4. Limitations
* All results in this folder are kernel-level (one attention layer, profiler and CUDA-graph timing). The selector and the fused path of `agent_workload/` were not run inside a serving engine. Their serving impact is estimated only through the per-step model (plan + 32 layers).
* Our GPU is the 64 GB HBM2e H100 (1.6 TB/s). On H100 SXM (3.35 TB/s) distinct reads cost about half as much, so the break-even moves. The model can be refit with `fit_selector.py` from a few hundred measurements.
* Shared node lengths are page-aligned (multiples of 16). With page size 1 (SGLang) the flat plan does not need this. We did not repeat the map at page size 1; Exp1 showed that page size costs <= 1.3 pp of bandwidth (5 pp for tensor-core MHA decode on skewed batches).
* The stock-wrapper diagnosis applies to FlashInfer 0.2.0.post1. Later versions may choose the backend differently.
* The selector chooses only between flat and our fused cascade (FA2 shared template). FA3-template plans were sometimes 5% better (`ours_best` in T4) but are not modeled.
* Random traces come from our own generator (no public agent KV traces were available offline). The grids-only model, which never saw a trace, does almost as well, but real agent traces could have other statistics.
* Cheap re-reads are attributed to the L2 cache from timings only. No hardware counters were recorded, and the duplicated-page test covers only the CUDA-core kernel.
* No workload with uniformly distributed unique lengths was run.
* The oracle combines measurements from two runs, so run-to-run noise is included in the regret. The oracle from the selector run alone is within 0.6% of the combined oracle.

## 5. Reproduction
```bash
# on the cluster (all compute through sbatch on compute nodes; qos acc_ehpc)
cd /gpfs/projects/etur76/flashinfer-repro/agent_workload
GRID=smoke sbatch -J C_smoke run_agent.sbatch                      # correctness smoke test (4 configs)
for s in 0 1 2 3 4 5; do GRID=A SHARD=$s NSHARDS=6 sbatch -J C_A$s run_agent.sbatch; done   # ratio x batch
for s in 0 1 2; do GRID=B SHARD=$s NSHARDS=3 sbatch -J C_B$s run_agent.sbatch; done         # depth x branching
GRID=C sbatch -J C_C0 run_agent.sbatch                             # parallel generation (paper setting)
GRID=Ttrain sbatch -J C_Ttr run_agent.sbatch                       # 100 training traces
for s in 0 1; do GRID=Ttest SHARD=$s NSHARDS=2 sbatch -J C_Tte$s run_agent.sbatch; done     # 200 held-out traces
GRID=TMHA sbatch -J C_TM run_agent.sbatch                          # 60 held-out MHA traces
GRID=P sbatch -J C_P0 run_agent.sbatch                             # append mode
sbatch -J C_diag --account=etur76 --qos=acc_ehpc --gres=gpu:1 --cpus-per-task=20 --time=00:30:00 \
  -o ../logs/agent/C_diag_%j.out --wrap "set +u; source ../scripts/common.sh; python diag_breakdown.py"
# fit the model (CPU, numpy+scipy), copy costmodel*.json to results/agent/, then
python fit_selector.py      # -> costmodel.json, costmodel_grids.json, model_eval.csv, costmodel_coefficients.csv
for s in 0 1 2; do GRID=SEL SHARD=$s NSHARDS=3 EXTRA="--flatdup 0" sbatch -J C_SEL$s run_agent.sbatch; done  # online selector
python analyze.py && python report.py && python rule.py > ../results/agent/rule_thresholds.txt
python rule.py costmodel_grids.json > ../results/agent/rule_thresholds_grids.txt
```
Files: `workload.py` (generator), `variants.py` (all attention variants, Triton gather/merge kernels, reference), `bench_agent.py` (grids, verification, timing), `costmodel.py` (features, NNLS fit, closed-form node gain, selector), `fit_selector.py`, `analyze.py` (heatmaps), `report.py` (tables, regime/selector figures), `rule.py`, `diag_breakdown.py`, `run_agent.sbatch`.

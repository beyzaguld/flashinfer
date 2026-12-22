# CS58010 Group 2: Reproducing and Extending FlashInfer

We reproduce the kernel and serving results of FlashInfer (MLSys 2025) on MareNostrum 5 and improve on them in two ways: a
low-overhead launch path with adaptive kernel dispatch, and composable attention for shared prefixes, up to tree attention
inside SGLang. This repository holds the code, the raw results and the reports.

* Final report: [`final_report/CS58010_Group2_Final_Report.pdf`](final_report/CS58010_Group2_Final_Report.pdf)
* Draft report: [`draft_report/CS58010_Group2_Draft_Report.pdf`](draft_report/CS58010_Group2_Draft_Report.pdf)
* Use of AI: [`ai_usage_summary/CS58010_Group2_AI_Usage_Summary.pdf`](ai_usage_summary/CS58010_Group2_AI_Usage_Summary.pdf)

Cluster location (shared group space): `/gpfs/projects/etur76/flashinfer-repro`

## Main results

| Part | Result |
|---|---|
| Experiment 1, kernels (paper Fig. 8) | FlashInfer is 1.09-1.36x faster than FlashAttention-2/3 on skewed batches (paper: 1.09-1.49x); no gain on constant and uniform lengths |
| Experiment 2, serving (paper Fig. 7) | median inter-token latency 1.38x (ShareGPT) and 1.57x (Variable) better than SGLang's Triton backend (paper: 1.61x and 3.25x); 0.90-1.05x once a CUDA-graph sizing artifact of the Triton backend is removed |
| Improvement 1a, FastRun | launch cost per decode call from 184-232 µs to about 15 µs, bit-identical outputs |
| Improvement 1b, dispatcher | held-out workloads with CUDA graphs: 1.4-3.5% faster than a static rule, 7-21% faster than the kernel SGLang 0.3.4 uses |
| Improvement 2a, fused cascade | 1.07-1.24x over FlashInfer's cascade wrapper with the FA2 template forced (GQA-4, depth 1-4) |
| Improvement 2b, plan selector | 1.08x (GQA-4) and 1.26x (MHA) over flat decode on held-out agent traces |
| Improvement 2c, tree attention in SGLang | 8K shared prefix, 128 requests: 2.49x the throughput of stock SGLang (1.47x of it from FlashInfer's tensor-core decode) and 1.55x that of the same build without the tree |

## Environment

| Component | Version | Notes |
|---|---|---|
| GPU | NVIDIA H100 **64 GB HBM2e** (MN5 ACC node, 4 per node) | 132 SMs, 1.63 TB/s theoretical BW (paper: H100 SXM 80 GB, 3.35 TB/s) |
| Python | 3.11.5 (`/apps/ACC/PYTHON/3.11.5/GCC`) + venv `env/fi` | the `python/3.11.5-gcc` module is **not** loaded (it needs mkl+hdf5 and leaks PYTHONPATH) |
| CUDA toolkit | 12.4 (`module load cuda/12.4`) | same as paper |
| PyTorch | 2.4.0+cu124 | same as paper |
| FlashInfer | 0.2.0.post1 (AOT wheel cu124/torch2.4) | paper evaluates "FlashInfer v0.2" |
| FlashAttention-2 | 2.6.3 (prebuilt wheel) | = version on FA main at the paper's commit c1d146c |
| FlashAttention-3 | `flashattn_hopper` 3.0.0b1 built from commit **c1d146c** (`hopper/`) | the exact commit cited in the paper (footnote 6) |
| Triton | 3.0.0 | |

The cluster has no internet. All wheels are in `wheels/` (installed with `--no-index`); the exact
package set is in `scripts/requirements.lock` and `scripts/pip_freeze_cluster.txt`; training the dispatcher also needs
scikit-learn.

### Using it in a job (always use compute nodes, via sbatch)

```bash
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh   # loads cuda/12.4, activates env/fi, redirects caches
python your_script.py
```

`common.sh` keeps every cache (pip, triton, torch extensions) under the project directory.

Slurm: account `etur76`. Use `acc_debug` (max 2 h, **1 job at a time per user**, starts quickly) or `acc_ehpc` (max 3 days, priority queue).

### Re-creating the environment from scratch
1. On a machine with internet: download the wheels listed in `scripts/requirements.lock`
   (Linux x86_64, cp311; torch from `https://download.pytorch.org/whl/cu124`), the FlashInfer
   0.2.0.post1 cu124/torch2.4 wheel and the flash-attn 2.6.3 cu123/torch2.4 wheel. Then
   `git clone flash-attention && git checkout c1d146c && git submodule update --init`.
2. rsync them to `wheels/` and `src/`.
3. `sbatch scripts/setup_env.sbatch` (venv + install + smoke test, about 2 min)
4. `sbatch --qos=acc_debug --time=02:00:00 scripts/build_fa3.sbatch` (FA3 build, about 4 min on 80 cores;
   needs `FAHOPPER_FORCE_BUILD=TRUE`, otherwise setup.py tries to download a wheel)

## Experiment 1: kernel performance (paper Sec. 4.2, Fig. 8)

`bench/bench_fig8.py`: batch size 16, 32 query heads, head dim 128, fp16.
* Sequence length distributions: constant 1024; uniform [512, 1024]; skewed = truncated Zipf
  (discrete power law p(l) ~ l^-a on [16, 16384], with a solved so that E[l] = 1024, and the batch rescaled to mean 1024).
  Constant uses 1 sample; uniform and skewed use 10 seeds (mean ± std).
* Decode: MHA (32/32), GQA-4 (32/8), GQA-8 (32/4). Metric is bandwidth utilization =
  (K+V bytes + q + o) / kernel time / peak BW.
* Prefill: causal MHA, qo_len = kv_len. Metric is FLOPs utilization = 4·H·D·Σ l(l+1)/2 / time / peak FP16 dense.
* Kernels:
  * `FlashInfer`, `FlashInfer-TC`: decode wrapper, paged KV (page 16, shuffled pages), CUDA-core and tensor-core decode
  * `FlashInfer-FA2/FA3[-paged]`: prefill wrapper (ragged or paged KV), FA2-style and FA3-style (Hopper) templates
  * `FA2`: flash_attn 2.6.3 (`flash_attn_with_kvcache` on a contiguous padded cache / `flash_attn_varlen_func`)
  * `FA2-paged256`: FA2 with block_table (page 256, FA2's minimum)
  * `FA3`: FlashAttention-3 at c1d146c (`flash_attn_with_kvcache` padded cache / `flash_attn_varlen_func`). FA3 at this commit has no paged KV.
* Timing: torch.profiler GPU kernel time (sum of all kernels in one call, e.g. split-KV + merge),
  L2 flushed before each call, 50 iterations. FlashInfer `plan()` is not timed. Wall-clock
  (`triton.testing.do_bench`, also L2-flushed) is stored in the `wall_ms` column.
* Correctness: every kernel is compared against an fp32 reference (decode) or FA2 (prefill), see `max_abs_err`.

Run: `sbatch --export=ALL,PART=main scripts/run_exp1.sbatch` (`PART` = main | pagesize | sweep | all) and, in a GPU
job, `python bench/bench_cudagraph.py` (eager against CUDA graph), then
`python analysis/plot_fig8.py --results results --out results/figures`.

See `results/EXP1_REPORT.md` for results and analysis.

## Experiment 2: end-to-end serving (paper Sec. 4.1, Fig. 7)

SGLang 0.3.4 with the FlashInfer and Triton attention backends, Llama 3.1 8B Instruct (fp16) on one H100,
ShareGPT and a Variable (512-2048 token prompts) workload. Code in `exp2/`, results and analysis in
`results/exp2/EXP2_SUMMARY.md`.

Setup: download the wheels in `exp2/scripts/sglang_wheel_urls.txt` to `wheels_sglang/`, copy the FlashInfer wheel there, and
run `sbatch exp2/scripts/setup_sglang.sbatch`. Experiment: `bash exp2/scripts/submit_main.sh`, then
`sbatch exp2/scripts/analyze.sbatch`.

## Improvement 1: low-overhead launch path and adaptive dispatch

Code in `improve_adaptive/`. `FastRun` (1a) removes FlashInfer 0.2's per-call host overhead, and a per-batch dispatcher (1b)
picks the attention kernel from the sequence lengths. Results, analysis and the commands to reproduce them (Sec. 8) are in
`results/adaptive/ADAPTIVE_SUMMARY.md`.

## Improvement 2: composable attention for shared prefixes

* **2a, 2b: fused cascade and plan selector** (`agent_workload/`): shared-prefix tree workloads, a cascade that runs all
  shared tree nodes in one launch, and a cost model that decides when sharing pays off. Results, analysis and commands
  (Sec. 5) are in `results/agent/AGENT_SUMMARY.md`.
* **2c: tree attention in SGLang** (`improve_tree/`): the server integration. A whole prefix tree runs in one launch of
  FlashInfer's paged prefill kernel, with mixed prefill/decode steps and incremental matching of waiting requests against
  the prefix cache. Results are in `results/tree/` and in Sec. VII-G and Appendix D of the final report.

### Running tree attention

The server uses the environment of Experiment 2. `patch_sglang034_prefill_backend.py` lets the `stock` build select the FA2
prefill template, and `improve_tree/install.sh` builds a patched copy of SGLang 0.3.4 in `improve_tree/build`. The server flag
`--enable-tree-attention` turns tree attention on, and SGLang's `--enable-mixed-chunk` adds mixed steps.

```bash
python exp2/scripts/patch_sglang034_prefill_backend.py
bash improve_tree/install.sh
sbatch improve_tree/bench/run.sbatch tree prefix 1
```

The arguments are the build (`stock`, `flat`, `flat-mixed`, `tree-decode`, `tree`), the sweep (`concurrency`, `prefix`,
`apps`, `rate`, `parallel`, `agents`, `queue`, `levels`, `outputs`) and the seeds. Results of three seeds are in
`results/tree/raw/`, and `python improve_tree/bench/summarize.py results/tree/raw results/tree/summary.csv` averages them.
`results/tree/ablation/` holds comparisons with variants that are not part of this code, such as two launches, other sharing
levels, the flat build on CUDA cores (`TENSOR_CORE_GROUP_SIZE = 64`) and a 70B-shaped model. `output_agreement.csv` is
written by `improve_tree/bench/compare_outputs.py <folder>` from the texts of the `outputs` sweep.

The tests run in a GPU job after `source exp2/scripts/env_sglang.sh`:

```bash
PYTHONPATH=improve_tree/build python improve_tree/tests/test_tree_extend.py
PYTHONPATH=improve_tree/build python improve_tree/tests/test_one_launch.py
PYTHONPATH=improve_tree/build python improve_tree/tests/test_queue_match.py
```

## Figures of the final report

```bash
python analysis/plot_report.py --out final_report/figures
```

## Repository layout

| Path | Content |
|---|---|
| `scripts/` | offline environment setup, FA3 build, Exp1 job |
| `bench/`, `analysis/` | Experiment 1 benchmarks and plots, figures of the final report |
| `exp2/` | Experiment 2: SGLang environment, serving benchmark, analysis |
| `improve_adaptive/` | Improvement 1: FastRun and adaptive dispatcher |
| `agent_workload/` | Improvement 2a, 2b: agent workloads, fused cascade and plan selector |
| `improve_tree/` | Improvement 2c: tree attention in SGLang |
| `results/` | all results, figures and per-part summaries |
| `final_report/` | final report: LaTeX sources and compiled PDF |
| `draft_report/` | draft report of 18 December (`CS58010_Group2_Draft_Report.pdf`); LaTeX sources and PDF (`main.pdf`) of the version before it |
| `ai_usage_summary/` | how AI was used in the project |
| `paper.pdf` | the FlashInfer paper |

Model weights, datasets, Python environments and wheels are not included (they are on the cluster).

## Contributions

| Member | Work | Folders |
|---|---|---|
| Beyzagül Demir | environment including the SGLang setup, Experiment 1, Improvement 1 | `scripts/`, `bench/`, `analysis/`, `improve_adaptive/`, SGLang setup in `exp2/scripts/` |
| Çağrı Altınüzengi | SGLang serving benchmarks, Experiment 2 | `exp2/` |
| Deniz Elbek | Improvement 2, including the SGLang integration | `agent_workload/`, `improve_tree/` |

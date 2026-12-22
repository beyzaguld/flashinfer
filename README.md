# CS58010 Group 2: FlashInfer reproduction on MareNostrum 5

Cluster location (shared group space): `/gpfs/projects/etur76/flashinfer-repro`
This repository holds the code, results and report of the project.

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
package set is in `scripts/requirements.lock` and `env/pip_freeze.txt`.

### Using it in a job (always use compute nodes, via sbatch)

```bash
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh   # loads cuda/12.4, activates env/fi, redirects caches
python your_script.py
```

`common.sh` keeps every cache (pip, triton, torch extensions) under the project directory, because
the home quota is almost full (71/80 GB).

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

Run: `sbatch --export=ALL,PART=main scripts/run_exp1.sbatch` (`PART` = main | pagesize | sweep | all), then
`python analysis/plot_fig8.py --results results --out results/figures`.

See `results/EXP1_REPORT.md` for results and analysis.

## Experiment 2: end-to-end serving (paper Sec. 4.1, Fig. 7)

SGLang 0.3.4 with the FlashInfer and Triton attention backends, Llama 3.1 8B Instruct (fp16) on one H100,
ShareGPT and a Variable (512-2048 token prompts) workload. Code in `exp2/`, results and analysis in
`results/exp2/EXP2_SUMMARY.md`.

## Improvements

* **Low-overhead launch path and adaptive dispatch** (`improve_adaptive/`): `FastRun` removes FlashInfer 0.2's
  per-call host overhead; a per-batch dispatcher picks the attention kernel. See `results/adaptive/ADAPTIVE_SUMMARY.md`.
* **Composable formats for agent workloads** (`agent_workload/`): shared-prefix tree workloads, a fused cascade
  attention path and a cost-model plan selector. See `results/agent/AGENT_SUMMARY.md`.

## Repository layout

| Path | Content |
|---|---|
| `scripts/` | offline environment setup, FA3 build, Exp1 job |
| `bench/`, `analysis/` | Experiment 1 benchmarks and plots |
| `exp2/` | Experiment 2: SGLang environment, serving benchmark, analysis |
| `improve_adaptive/` | Improvement 1: FastRun and adaptive dispatcher |
| `agent_workload/` | Improvement 2: agent workloads and fused cascade |
| `improve_tree/` | Improvement 3: one-launch tree attention and incremental queue matching for shared prefixes in SGLang |
| `results/` | all results, figures and per-part summaries |
| `report/` | LaTeX report (`main.tex`, `sections/`, `figures/`) and compiled `main.pdf` |

Model weights, datasets, Python environments and wheels are not included (they are on the cluster).

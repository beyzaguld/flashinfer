# CS58010 Group 2: FlashInfer reproduction on MareNostrum 5

Cluster location (shared group space): `/gpfs/projects/etur76/flashinfer-repro`
This repository holds the code, results and report of the project.

## Environment (done)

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

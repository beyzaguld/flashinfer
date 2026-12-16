# Source this file inside every batch job:  source $ROOT/scripts/common.sh
# Environment for the CS58010 Group 2 FlashInfer reproduction on MareNostrum 5 (ACC partition).
export ROOT=/gpfs/projects/etur76/flashinfer-repro

set +u  # module/Lmod scripts reference unset variables
module purge >/dev/null 2>&1
module load cuda/12.4 >/dev/null 2>&1
# Python 3.11.5 from /apps, used directly: the python/3.11.5-gcc module needs mkl+hdf5 and sets
# PYTHONHOME/PYTHONPATH, which would leak its site-packages into our venv.
export PY311=/apps/ACC/PYTHON/3.11.5/GCC/bin/python3
export LD_LIBRARY_PATH=/apps/ACC/PYTHON/3.11.5/GCC/lib:${LD_LIBRARY_PATH:-}
unset PYTHONHOME PYTHONPATH

# keep every cache out of $HOME (home quota is almost full)
export PIP_CACHE_DIR=$ROOT/cache/pip
export XDG_CACHE_HOME=$ROOT/cache/xdg
export TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCH_EXTENSIONS_DIR=$ROOT/cache/torch_extensions
export TMPDIR=${TMPDIR:-$ROOT/cache/tmp}
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

# no internet on MN5
export PIP_NO_INDEX=1
export PIP_FIND_LINKS=$ROOT/wheels
export HF_HUB_OFFLINE=1

export TORCH_CUDA_ARCH_LIST="9.0"

if [ -f "$ROOT/env/fi/bin/activate" ]; then
  source "$ROOT/env/fi/bin/activate"
fi

# Source inside job scripts: VENV=sglang source $ROOT/exp2/scripts/env_sglang.sh
set +u
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
deactivate 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OUTLINES_CACHE_DIR=$ROOT/cache/outlines
VENV=${VENV:-sglang}
[ -f $ROOT/env/$VENV/bin/activate ] && source $ROOT/env/$VENV/bin/activate

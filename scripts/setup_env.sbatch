#!/bin/bash
#SBATCH --job-name=fi_setup
#SBATCH --account=etur76
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
set -eo pipefail
cd $ROOT
echo "node: $(hostname)"; $PY311 --version; nvcc --version | tail -2

if [ ! -f env/fi/bin/activate ]; then
  $PY311 -m venv env/fi
fi
source env/fi/bin/activate
python -m pip install --no-index --find-links wheels --upgrade pip 2>/dev/null || true
python -m pip install --no-index --find-links wheels -r $ROOT/scripts/requirements.lock
python -m pip install --no-index --find-links wheels --no-deps \
  wheels/flashinfer-0.2.0.post1+cu124torch2.4-cp311-cp311-linux_x86_64.whl \
  wheels/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

python - <<'EOF'
import torch, flashinfer, flash_attn
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("flashinfer", flashinfer.__version__, "flash_attn", flash_attn.__version__)
from flash_attn import flash_attn_with_kvcache
q = torch.randn(4, 1, 32, 128, device="cuda", dtype=torch.half)
k = torch.randn(4, 512, 8, 128, device="cuda", dtype=torch.half)
o = flash_attn_with_kvcache(q, k, k, cache_seqlens=torch.full((4,), 500, dtype=torch.int32, device="cuda"))
print("FA2 kvcache OK", o.shape)
o2 = flashinfer.single_decode_with_kv_cache(q[0, 0], k[0, :500], k[0, :500])
print("FlashInfer single decode OK, max diff vs FA2:", (o2 - o[0, 0]).abs().max().item())
EOF
pip freeze > $ROOT/env/pip_freeze.txt
echo SETUP_DONE

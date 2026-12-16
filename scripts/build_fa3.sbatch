#!/bin/bash
# Build FlashAttention-3 (hopper/) from the commit used in the paper (c1d146c).
#SBATCH --job-name=fa3_build
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
set -eo pipefail
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
echo "node: $(hostname)"; nvcc --version | tail -2; gcc --version | head -1
cd $ROOT/src/flash-attention/hopper
export FAHOPPER_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-32}   # setup.py also passes --threads 4 to nvcc
mkdir -p $ROOT/wheels/fa3
time python setup.py bdist_wheel -d $ROOT/wheels/fa3 > $ROOT/logs/fa3_build_full_${SLURM_JOB_ID}.log 2>&1 || { tail -80 $ROOT/logs/fa3_build_full_${SLURM_JOB_ID}.log; exit 1; }
grep -iE "error|warning: .*deprecated" $ROOT/logs/fa3_build_full_${SLURM_JOB_ID}.log | head -20 || true
ls -la $ROOT/wheels/fa3/
pip install --no-index --no-deps --force-reinstall $ROOT/wheels/fa3/*.whl
cd $ROOT
python - <<'EOF'
import torch, flash_attn_interface as fa3
q = torch.randn(16, 1, 32, 128, device="cuda", dtype=torch.half)
k = torch.randn(16, 1024, 8, 128, device="cuda", dtype=torch.half)
o = fa3.flash_attn_with_kvcache(q, k, k, cache_seqlens=torch.full((16,), 1000, dtype=torch.int32, device="cuda"))
from flash_attn import flash_attn_with_kvcache
o2 = flash_attn_with_kvcache(q, k, k, cache_seqlens=torch.full((16,), 1000, dtype=torch.int32, device="cuda"))
print("FA3 kvcache OK, max diff vs FA2", (o - o2).abs().max().item())
qv = torch.randn(4096, 32, 128, device="cuda", dtype=torch.half)
cu = torch.tensor([0, 1024, 2048, 3072, 4096], dtype=torch.int32, device="cuda")
out = fa3.flash_attn_varlen_func(qv, qv, qv, cu, cu, 1024, 1024, causal=True)
out = out[0] if isinstance(out, tuple) else out
print("FA3 varlen OK", out.shape)
EOF
echo FA3_DONE

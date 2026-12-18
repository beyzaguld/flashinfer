#!/bin/bash
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/adaptive/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/adaptive/%x_%j.out
# usage: sbatch -J B_grid_x grid.sbatch <bench_grid.py args>
set +u
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
set -eo pipefail
cd $ROOT
echo "node $(hostname) gpu $CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm --format=csv
python improve_adaptive/bench_grid.py "$@"
chmod -R g+rwX $ROOT/results/adaptive $ROOT/improve_adaptive 2>/dev/null || true

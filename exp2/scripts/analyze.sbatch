#!/bin/bash
#SBATCH --job-name=A_e2_analyze
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
set +u
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh   # env/fi has pandas + matplotlib
set -eo pipefail
python $ROOT/exp2/analysis/exp2_analyze.py $ROOT ${EXTRA:-}
python $ROOT/exp2/analysis/exp2_fig7_final.py $ROOT
chmod -R g+rwX $ROOT/results/exp2 2>/dev/null || true
echo ANALYZE_DONE

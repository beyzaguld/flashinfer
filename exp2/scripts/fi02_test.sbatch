#!/bin/bash
#SBATCH --job-name=A_fi02_test
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
VENV=sglang
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
T=$ROOT/exp2/bench/fi02_paged_prefill_test.py
echo "### fa2 poisoned"; python $T 100 poison fa2 2>&1 | tail -3
echo "### fa3 poisoned"; python $T 100 poison fa3 2>&1 | tail -3
echo TEST_DONE

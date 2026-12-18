#!/bin/bash
# Agent-workload (shared-prefix) benchmark, agent C. Env: GRID, SHARD, NSHARDS, EXTRA
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/agent/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/agent/%x_%j.out
set +u
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
set -eo pipefail
cd $ROOT/agent_workload
GRID=${GRID:-smoke}; SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-1}
mkdir -p $ROOT/results/agent
echo "node $(hostname) grid $GRID shard $SHARD/$NSHARDS"; nvidia-smi --query-gpu=name,memory.total --format=csv
python bench_agent.py --grid $GRID --shard $SHARD --nshards $NSHARDS \
   --out $ROOT/results/agent/grid${GRID}_${SHARD}.csv $EXTRA
chmod -R g+rwX $ROOT/results/agent $ROOT/agent_workload 2>/dev/null || true

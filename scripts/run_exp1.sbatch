#!/bin/bash
# Experiment 1: FlashInfer vs FlashAttention kernel benchmarks (paper Sec. 4.2, Fig. 8) + scalability sweep.
#SBATCH --job-name=fi_exp1
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
set -uo pipefail
source /gpfs/projects/etur76/flashinfer-repro/scripts/common.sh
cd $ROOT
PART=${PART:-all}
OUT=$ROOT/results
mkdir -p $OUT
echo "node: $(hostname)  part: $PART"; nvidia-smi; pip freeze | grep -iE "torch|flash|triton"

if [[ $PART == all || $PART == main ]]; then
  # (1) Fig. 8 setting: batch 16, constant / uniform / skewed, MHA + GQA-4 + GQA-8 decode, MHA causal prefill
  python bench/bench_fig8.py --out $OUT/fig8_main.csv --batch-sizes 16 --mean-lens 1024 --seeds 10 --iters 50
fi

if [[ $PART == all || $PART == pagesize ]]; then
  # (2) Ablation: FlashInfer page size 1 (what SGLang uses) for decode
  python bench/bench_fig8.py --out $OUT/fig8_page1.csv --modes decode --batch-sizes 16 --mean-lens 1024 --seeds 10 --page-size 1 --iters 50
fi

if [[ $PART == all || $PART == sweep ]]; then
  # (3) Extension of the "limited kernel benchmarks" weakness: batch size x mean length sweep
  SWEEP_BS=${SWEEP_BS:-1,4,16,64,128}
  python bench/bench_fig8.py --out $OUT/sweep_bs${SWEEP_BS//,/_}.csv --batch-sizes $SWEEP_BS --mean-lens 256,1024,4096 \
      --seeds 3 --iters 20 --wall 0 --max-prefill-tokens 300000
fi
echo EXP1_DONE

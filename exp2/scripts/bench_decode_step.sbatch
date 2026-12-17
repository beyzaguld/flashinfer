#!/bin/bash
#SBATCH --job-name=A_e2_decstep
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
VENV=${VENV:-sglang}
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
MODEL=$ROOT/models/Llama-3.1-8B-Instruct
OUT=$ROOT/results/exp2/decode_step; mkdir -p $OUT
for B in flashinfer triton; do for CTX in "" "--context-length 4096"; do for CG in "" "--disable-cuda-graph"; do
  echo "### $VENV $B ctx='$CTX' cg='$CG'"
  python $ROOT/exp2/bench/bench_decode_step.py --model-path $MODEL --dtype float16 --attention-backend $B $CTX $CG \
    --mem-fraction-static 0.6 --batch-size 1 4 16 32 64 96 128 160 --input-len 512 1024 --output-len 32 2>&1 | grep -E "RESULT|SKIP|Error" | sed "s/^RESULT /RESULT {\"venv\": \"$VENV\", /; s/, {/, /" 
done; done; done | tee $OUT/decode_step_${VENV}_${SLURM_JOB_ID}.txt
echo DECSTEP_DONE

#!/bin/bash
#SBATCH --job-name=A_sgl_smoke
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
# Smoke test: launch SGLang with each attention backend, send greedy requests, compare outputs.
VENV=${VENV:-sglang}
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
set -eo pipefail
MODEL=$ROOT/models/Llama-3.1-8B-Instruct
OUT=$ROOT/results/exp2/smoke; mkdir -p $OUT
PORT=$((30000 + SLURM_JOB_ID % 20000))
for B in flashinfer triton; do
  setsid python -m sglang.launch_server --model-path $MODEL --dtype float16 --attention-backend $B --host 127.0.0.1 --port $PORT > $OUT/server_${VENV}_${B}.log 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health 2>/dev/null | grep -q 200 && break; kill -0 $SPID || { tail -40 $OUT/server_${VENV}_${B}.log; exit 1; }; sleep 5; done
  echo "== $B up after $((i*5)) s"
  for P in "The capital of France is" "Explain in one sentence what attention is in a transformer."; do
    curl -s http://127.0.0.1:$PORT/generate -H 'Content-Type: application/json' \
      -d "{\"text\": \"$P\", \"sampling_params\": {\"max_new_tokens\": 48, \"temperature\": 0}}" | tee -a $OUT/gen_${VENV}_${B}.json; echo
  done
  kill -- -$SPID; sleep 10; kill -9 -- -$SPID 2>/dev/null || true; sleep 5; nvidia-smi --query-gpu=memory.used --format=csv
done
grep -iE "cuda graph|capture" $OUT/server_${VENV}_*.log | head
echo SMOKE_DONE

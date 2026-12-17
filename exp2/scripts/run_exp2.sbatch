#!/bin/bash
#SBATCH --job-name=A_exp2
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
# Exp2 (paper Sec 4.1 / Fig 7): SGLang server + bench_serving client in the same job.
# Env vars (set with sbatch --export=ALL,...):
#   VENV=sglang  BACKEND=flashinfer|triton  DATASET=sharegpt|variable  RATES="1 2 4"  REPS=3
#   NPROMPTS_MIN=300 NPROMPTS_PER_RATE=100 NPROMPTS_MAX=1200  TAG=name  EXTRA_SERVER_ARGS="--disable-cuda-graph"
VENV=${VENV:-sglang}
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
set -eo pipefail
BACKEND=${BACKEND:-flashinfer}; DATASET=${DATASET:-sharegpt}
RATES=${RATES:-"1 2 4 8"}; REPS=${REPS:-1}
NMIN=${NPROMPTS_MIN:-300}; NPER=${NPROMPTS_PER_RATE:-100}; NMAX=${NPROMPTS_MAX:-1200}
TAG=${TAG:-${VENV}_${BACKEND}_${DATASET}}
MODEL=$ROOT/models/Llama-3.1-8B-Instruct
DATA=$ROOT/data/ShareGPT_V3_unfiltered_cleaned_split.json
OUT=$ROOT/results/exp2/raw/$TAG; mkdir -p $OUT
PORT=$((20000 + (SLURM_JOB_ID % 4000) * 10))  # spaced by 10: sglang also binds port+1 (nccl)
echo "job $SLURM_JOB_ID node $(hostname) tag $TAG backend $BACKEND dataset $DATASET rates '$RATES' reps $REPS extra '$EXTRA_SERVER_ARGS'"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv | tee $OUT/gpu_${SLURM_JOB_ID}.csv
python -c "import torch,sglang,flashinfer,vllm,triton;print('torch',torch.__version__,'sglang',sglang.__version__,'flashinfer',flashinfer.__version__,'vllm',vllm.__version__,'triton',triton.__version__)" | tee $OUT/versions_${SLURM_JOB_ID}.txt

NSTART=0
start_server() {
  NSTART=$((NSTART+1)); SLOG=$OUT/server_${SLURM_JOB_ID}_s${NSTART}.log
  setsid python -m sglang.launch_server --model-path $MODEL --dtype float16 --attention-backend $BACKEND \
    --host 127.0.0.1 --port $PORT --log-level info $EXTRA_SERVER_ARGS > $SLOG 2>&1 &
  SPID=$!
  # wait until the server finished its own warmup request ("fired up"); /health alone is too early
  # (a /flush_cache during the internal warmup crashes sglang 0.3.4's radix cache)
  for i in $(seq 1 120); do
    grep -q "fired up and ready" $SLOG 2>/dev/null && break
    if ! kill -0 $SPID 2>/dev/null; then echo "server died at startup"; tail -50 $SLOG; exit 1; fi
    sleep 5
  done
  grep -q "fired up and ready" $SLOG || { echo "server did not come up"; tail -30 $SLOG; exit 1; }
  grep -q "address already in use" $SLOG && { echo "port clash"; exit 1; }
  sleep 5; echo "server start #$NSTART up after ~$((i*5)) s"
}
stop_server() { kill -- -$SPID 2>/dev/null || true; sleep 8; kill -9 -- -$SPID 2>/dev/null || true; pkill -9 -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true; sleep 2; }
trap stop_server EXIT
start_server
curl -s http://127.0.0.1:$PORT/get_server_args > $OUT/server_args_${SLURM_JOB_ID}.json; echo
grep -i "cuda graph\|max_total_num_tokens\|Capture" $SLOG | head -5 || true

if [ "$DATASET" = "sharegpt" ]; then
  DARGS="--dataset-name sharegpt --dataset-path $DATA"
else
  # Variable: input length uniform in [512, 2048] (2048*0.25=512), output uniform in [64, 256]
  DARGS="--dataset-name random --dataset-path $DATA --random-input-len 2048 --random-output-len 256 --random-range-ratio 0.25"
fi
bench() { # rate nprompts seed outfile
  if ! kill -0 $SPID 2>/dev/null || ! curl -s -m 10 -o /dev/null http://127.0.0.1:$PORT/health; then
    echo -n "SERVER_CRASHED (see $SLOG) -> restarting; "; stop_server; start_server > $OUT/.restart_$SLURM_JOB_ID; tr '\n' ' ' < $OUT/.restart_$SLURM_JOB_ID
  fi
  curl -s http://127.0.0.1:$PORT/flush_cache >/dev/null || true
  sleep 2
  python -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --model $MODEL --tokenizer $MODEL \
    $DARGS --num-prompts $2 --request-rate $1 --seed $3 --output-file $4 --disable-tqdm 2>&1 | \
    grep -E "Successful|duration|Request throughput|Output token|Median TTFT|P99 TTFT|Median ITL|P99 ITL|Median TPOT" | tr -s ' ' | tr '\n' ';'
  echo
}
echo "warmup"; bench 4 64 1000 $OUT/warmup_${SLURM_JOB_ID}.jsonl
for rep in $(seq ${REP_START:-1} $REPS); do
  for r in $RATES; do
    N=$(python -c "print(int(min($NMAX, max($NMIN, $NPER*$r))))")
    echo -n "rep $rep rate $r n $N : "
    bench $r $N $rep $OUT/rate${r}_rep${rep}_${SLURM_JOB_ID}.jsonl
  done
done
grep -l "illegal memory\|Traceback" $OUT/server_${SLURM_JOB_ID}_s*.log && echo "NOTE: server crash(es) above" || true
chmod -R g+rwX $OUT 2>/dev/null || true
echo EXP2_DONE

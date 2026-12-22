#!/bin/bash
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
set -eo pipefail

mode=${1:?stock, flat, flat-mixed, tree-decode or tree}
sweep=${2:?concurrency, prefix, apps, rate, parallel, agents, queue, levels or outputs}
shift 2
seeds=${*:-1 2 3}

tree=${TREE:-$ROOT/improve_tree}
model=$ROOT/models/Llama-3.1-8B-Instruct
results=${RESULTS:-$ROOT/results/tree/raw}
mkdir -p "$results"

flags=()
if [ "$mode" = stock ]; then
  export SGLANG_FI_PAGED_PREFILL_BACKEND=fa2
else
  [ -d "$tree/build/sglang" ] || { echo "run $tree/install.sh first" >&2; exit 1; }
  export PYTHONPATH=$tree/build
  flags+=(--cuda-graph-max-bs 512)
fi
case $mode in
  stock | flat) ;;
  flat-mixed) flags+=(--enable-mixed-chunk) ;;
  tree-decode) flags+=(--enable-tree-attention) ;;
  tree) flags+=(--enable-mixed-chunk --enable-tree-attention) ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
[ "$sweep" = queue ] && flags+=(--max-running-requests 128)

port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
log=$ROOT/logs/tree_${mode}_${sweep}_$(date +%m%d_%H%M%S)_$port.log
setsid python -m sglang.launch_server --model-path "$model" --dtype float16 \
  --attention-backend flashinfer --host 127.0.0.1 --port "$port" "${flags[@]}" > "$log" 2>&1 &
server=$!
trap 'kill -- -$server 2>/dev/null || true; wait $server 2>/dev/null || true' EXIT
until grep -q "fired up and ready" "$log"; do
  kill -0 $server 2>/dev/null || { tail -n 40 "$log"; exit 1; }
  sleep 2
done

load() {
  workload=$1
  shift
  python "$tree/bench/load.py" "$workload" --port "$port" --model "$model" \
    --dataset "$ROOT/data/ShareGPT_V3_unfiltered_cleaned_split.json" \
    --token-cache "$ROOT/cache/v2_sharegpt_tokens.npy" \
    --name "$mode" --output "$output" "$@"
}

for seed in $seeds; do
  output=$results/${sweep}_${mode}_$seed.jsonl
  : > "$output"
  short=(--unique 256 --unique-cv 0.5 --out-min 64 --out-max 256 --seed "$seed")
  case $sweep in
    concurrency)
      for c in 16 32 64 128 256 512; do
        load requests "${short[@]}" --prefix 8192 --concurrency $c --num $((3 * c + 100))
      done ;;
    prefix)
      for p in 0 512 2048 8192 32768; do
        load requests "${short[@]}" --prefix $p --concurrency 128 --num 500
      done ;;
    apps)
      for a in 1 4 16 64; do
        load requests "${short[@]}" --prefix 2048 --apps $a --concurrency 128 --num 500
      done ;;
    rate)
      for r in 4 8 12 16 20 24; do
        load requests --prefix 8192 --seed "$seed" --rate $r --num $((30 * r))
      done ;;
    parallel)
      for n in 1 2 4 8 16 32; do
        load requests --prefix 0 --unique 2048 --out-min 64 --out-max 256 --seed "$seed" \
          --samples $n --concurrency $((128 / n)) --num $((512 / n))
      done ;;
    agents)
      load agents --prefix 4096 --seed "$seed"
      load agents --prefix 8192 --apps 4 --seed "$seed"
      load agents --prefix 16384 --seed "$seed" ;;
    queue)
      for w in "2048 64" "8192 16" "8192 64" "2048 256"; do
        load requests "${short[@]}" --prefix ${w% *} --apps ${w#* } --concurrency 512 --num 1536
      done
      for c in 128 256 1024; do
        load requests "${short[@]}" --prefix 8192 --apps 16 --concurrency $c \
          --num $((c > 768 ? 2 * c : 1536))
      done ;;
    levels)
      for l in "8192:1 2048:32" "2048:1 4096:4 4096:4" "4096:1 2048:2 2048:2 2048:2 2048:2"; do
        for c in 128 256; do
          load requests "${short[@]}" --levels $l --concurrency $c --num $((4 * c))
        done
      done ;;
    outputs)
      for run in 1 2; do
        load requests "${short[@]}" --prefix 8192 --num 400 --texts "${output%.jsonl}_$run.json"
      done ;;
    *) echo "unknown sweep $sweep" >&2; exit 2 ;;
  esac
done

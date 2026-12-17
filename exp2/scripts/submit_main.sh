#!/bin/bash
# Main Exp2 sweep (config "noradix"): one job per (backend, dataset), 3 reps. Run on the login node (only sbatch).
# Other variants: EXTRA_SERVER_ARGS="--context-length 4096" (ctx4096), "--disable-cuda-graph", or no extra args (default).
cd /gpfs/projects/etur76/flashinfer-repro
CFG=${CFG:-sglang}; REPS=${REPS:-3}; X=${X:---disable-radix-cache}; V=${V:-noradix}
for B in flashinfer triton; do
  sbatch --parsable -J A_e2_${B:0:2}_sg --export=ALL,VENV=$CFG,BACKEND=$B,DATASET=sharegpt,REPS=$REPS,RATES="1 2 4 6 8 10 12 14 16 20 24 28 32 40",NPROMPTS_MAX=2000,EXTRA_SERVER_ARGS="$X",TAG=${CFG}__${B}__sharegpt__$V exp2/scripts/run_exp2.sbatch
  sbatch --parsable -J A_e2_${B:0:2}_var --export=ALL,VENV=$CFG,BACKEND=$B,DATASET=variable,REPS=$REPS,RATES="1 2 3 4 5 6 8 10 12 14 16 20",NPROMPTS_MAX=2000,EXTRA_SERVER_ARGS="$X",TAG=${CFG}__${B}__variable__$V exp2/scripts/run_exp2.sbatch
done

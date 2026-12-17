#!/bin/bash
#SBATCH --job-name=A_verify
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
cd /gpfs/projects/etur76/flashinfer-repro/models/Llama-3.1-8B-Instruct
cat > /tmp/sha_$SLURM_JOB_ID <<'X'
2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668  model-00001-of-00004.safetensors
09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15  model-00002-of-00004.safetensors
fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa  model-00003-of-00004.safetensors
92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b  model-00004-of-00004.safetensors
6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b  tokenizer.json
X
sha256sum -c /tmp/sha_$SLURM_JOB_ID && echo MODEL_SHA_OK
stat -c "%s %n" * ../../data/*
python3 -c "import json;d=json.load(open('/gpfs/projects/etur76/flashinfer-repro/data/ShareGPT_V3_unfiltered_cleaned_split.json'));print('sharegpt convs',len(d))"
chmod -R g+rwX /gpfs/projects/etur76/flashinfer-repro/models /gpfs/projects/etur76/flashinfer-repro/data

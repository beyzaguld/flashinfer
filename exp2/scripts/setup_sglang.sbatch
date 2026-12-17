#!/bin/bash
#SBATCH --job-name=A_sgl_setup
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
#SBATCH --error=/gpfs/projects/etur76/flashinfer-repro/logs/%x_%j.out
# Usage: sbatch setup_sglang.sbatch <venv_name> <flashinfer_wheel_filename>
VENV=${1:-sglang}
source /gpfs/projects/etur76/flashinfer-repro/exp2/scripts/env_sglang.sh
set -eo pipefail
FIWHL=${2:-flashinfer-0.2.0.post1+cu124torch2.4-cp311-cp311-linux_x86_64.whl}
W=$ROOT/wheels_sglang
cd $W
echo "node $(hostname)"
(sha256sum -c $ROOT/exp2/scripts/sglang_wheels.sha256 --quiet && echo SHA_OK) || echo "SHA_MISMATCH (see above)"
[ -f $ROOT/env/$VENV/bin/activate ] || $PY311 -m venv $ROOT/env/$VENV
source $ROOT/env/$VENV/bin/activate
python -m pip install --no-index --find-links $W --find-links $ROOT/wheels setuptools wheel
python -m pip install --no-index --find-links $W --find-links $ROOT/wheels -r $ROOT/exp2/scripts/sglang_req.lock
python -m pip install --no-index --no-deps $W/$FIWHL
python $ROOT/exp2/scripts/patch_sglang034_fi02.py
# pyairports on PyPI is now an empty placeholder; outlines only needs AIRPORT_LIST for an unused type enum -> stub
python -c "import pyairports.airports" 2>/dev/null || { SP=$(python -c "import site;print(site.getsitepackages()[0])"); mkdir -p $SP/pyairports; touch $SP/pyairports/__init__.py; echo "AIRPORT_LIST = []  # stub (exp2)" > $SP/pyairports/airports.py; }
python - <<'PY'
import torch, sglang, flashinfer, vllm, triton
print("torch", torch.__version__, torch.version.cuda, "sglang", sglang.__version__, "flashinfer", flashinfer.__version__, "vllm", vllm.__version__, "triton", triton.__version__)
print(torch.cuda.get_device_name(0))
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
print("import OK")
PY
pip freeze > $ROOT/env/$VENV.pip_freeze.txt
chmod -R g+rwX $ROOT/env/$VENV
echo SETUP_DONE

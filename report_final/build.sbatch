#!/bin/bash
#SBATCH -J R_latex
#SBATCH --account=etur76
#SBATCH --qos=acc_ehpc
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH -o /gpfs/projects/etur76/flashinfer-repro/report_final/build_%j.log
set +u
module load latex/20240430 >/dev/null 2>&1
cd /gpfs/projects/etur76/flashinfer-repro/report_final
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex | grep -E "Warning|Error|Output written" | head -30

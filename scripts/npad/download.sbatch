#!/bin/bash
#SBATCH --job-name=download
#SBATCH --partition=intel-128
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/$USER/myownllm/logs/%x-%j.out

set -euo pipefail
cd /home/$USER/myownllm || exit 1
export DATA=/scratch/global/$USER/myownllm
export PYTHONUNBUFFERED=1
source .venv/bin/activate

python -u scripts/data/sample_mix.py --out-dir "$DATA/raw2" --train-mb 6000 --val-mb 1 \
    --format jsonl --fw-files 2:220:4

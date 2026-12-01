#!/bin/bash
# Pré-tokeniza train.jsonl e val.jsonl em um nó de CPU (muitos núcleos, sem GPU).
#
#   sbatch scripts/slurm/pretokenize.sbatch
#SBATCH --job-name=pretok
#SBATCH --partition=intel-128
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/rvfdsouza/myOwnLLM/logs/%x-%j.out

set -euo pipefail
cd /home/rvfdsouza/myownllm || exit 1
export DATA=/scratch/global/rvfdsouza/myownllm
export PYTHONUNBUFFERED=1
source .venv/bin/activate

TOK=data/tokenizer/ptbr16k_50mb.model
for split in val train; do
  python scripts/data/pretokenize.py --tokenizer "$TOK" --input "$DATA/raw/$split.jsonl" \
    --output-dir "$DATA/shards" --split "$split" --workers "$SLURM_CPUS_PER_TASK"
done
cat "$DATA/shards/meta.json"

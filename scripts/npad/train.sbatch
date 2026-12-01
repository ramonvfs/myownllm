#!/bin/bash
# Treino (1 ou várias GPUs). Os argumentos depois do script vão direto para o train.py.
#
#   sbatch -p gpu-8-v100 scripts/slurm/train.sbatch --preset small --data-dir $DATA/shards \
#          --out-dir $DATA/runs/small-dev --max-tokens 2e8 --batch-size 16 --tokens-per-step 131072
#
#   # 4 GPUs (DDP): troque o --gres na linha de comando
#   sbatch -p gpu-4-a100 --gres=gpu:4 scripts/slurm/train.sbatch --preset base ...
#
# Preempção: se o job for cancelado, ressubmeta EXATAMENTE o mesmo comando;
# o train.py retoma do último checkpoint em --out-dir.
#SBATCH --job-name=gpt-train
#SBATCH --partition=gpu-8-v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/rvfdsouza/myOwnLLM/logs/%x-%j.out

set -euo pipefail
cd /home/rvfdsouza/myownllm || exit 1
export DATA=/scratch/global/rvfdsouza/myownllm
export PYTHONUNBUFFERED=1
# usa o ambiente já instalado no nó de login (os nós de GPU podem não ter internet)
source .venv/bin/activate

echo "job $SLURM_JOB_ID em $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

NGPU=${SLURM_GPUS_ON_NODE:-1}
if [ "$NGPU" -gt 1 ]; then
  torchrun --standalone --nproc_per_node="$NGPU" scripts/train.py "$@"
else
  python scripts/train.py "$@"
fi

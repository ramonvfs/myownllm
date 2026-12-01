#!/bin/bash
# Tabela de ablação: liga uma otimização por vez e mede throughput/MFU de cada configuração.
# Cada linha vai para $OUT/benchmark.jsonl.
#
#   sbatch -p gpu-4-a100 scripts/slurm/bench.sbatch small      # ou base
#
# Na V100 a precisão 16 bits é fp16 (+ GradScaler) e não há TF32; o script ajusta sozinho.
#SBATCH --job-name=gpt-bench
#SBATCH --partition=gpu-4-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/home/rvfdsouza/myOwnLLM/logs/%x-%j.out

set -uo pipefail
cd /home/rvfdsouza/myOwnLLM || exit 1
export DATA=/scratch/rvfdsouza/myownllm
export PYTHONUNBUFFERED=1
source .venv/bin/activate

PRESET=${1:-small}
BS=${BS:-16}                 # micro-batch; suba se sobrar memória
STEPS=${STEPS:-30}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
OUT=$DATA/bench/$PRESET-$(echo "$GPU" | tr ' ' '_')
mkdir -p "$OUT"
if [[ "$GPU" == *V100* ]]; then HALF=fp16; else HALF=bf16; fi

COMMON=(--preset "$PRESET" --data-dir "$DATA/shards" --out-dir "$OUT" --batch-size "$BS"
        --tokens-per-step $((BS * 1024)) --benchmark "$STEPS")

run() {  # run <tag> <flags...>
    echo "=== $1"
    python scripts/train.py "${COMMON[@]}" --tag "$1" "${@:2}" || echo "[falhou] $1"
}

run "0 baseline fp32"      --dtype fp32 --no-tf32 --attn manual --no-fused-adam --no-compile
run "1 +tf32"              --dtype fp32 --tf32    --attn manual --no-fused-adam --no-compile
run "2 +$HALF autocast"    --dtype $HALF --tf32   --attn manual --no-fused-adam --no-compile
run "3 +sdpa (flash)"      --dtype $HALF --tf32   --attn sdpa   --no-fused-adam --no-compile
run "4 +fused adamw"       --dtype $HALF --tf32   --attn sdpa   --fused-adam    --no-compile
run "5 +torch.compile"     --dtype $HALF --tf32   --attn sdpa   --fused-adam    --compile

echo
python - "$OUT/benchmark.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
base = rows[0]["tok_s"] if rows else 1
print(f"{'config':24s} {'ms/passo':>9s} {'tok/s':>10s} {'speedup':>8s} {'MFU':>6s} {'mem GB':>7s}")
for r in rows:
    mfu = f"{r['mfu']*100:5.1f}%" if r.get("mfu") else "   -"
    print(f"{r['tag']:24s} {r['ms_step']:9.1f} {r['tok_s']:10.0f} {r['tok_s']/base:7.2f}x {mfu:>6s} {r['mem_gb']:7.1f}")
EOF

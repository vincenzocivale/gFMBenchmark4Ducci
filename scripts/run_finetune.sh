#!/bin/bash
# Fine-tuning vs random initialisation (configs/finetune): CNN L4 from scratch, from the shuffle discriminator and from
# the MLM checkpoint, three queues side by side on one GPU, then the table. Resumable; a config whose checkpoint does
# not exist yet is skipped. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_finetune.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
LOGS=logs/finetune_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS" results/finetune
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
PIDS=(); N=0
for cfg in configs/finetune/*.yaml; do
  ck=$(sed -n 's/^init_from: *//p' "$cfg")
  if [ -n "$ck" ] && [ ! -f "$ck" ]; then echo "skipped $cfg: no checkpoint $ck"; continue; fi
  $PY -m training_scripts queue "$cfg" --results results/finetune > "$LOGS/$(basename "$cfg" .yaml).log" 2>&1 &
  PIDS+=($!); N=$((N + 1))
done
TOTAL=$((N * 58))
done_n() { ls results/finetune/*/*__s*.json 2>/dev/null | wc -l; }
( while true; do echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
kill "$MON" 2>/dev/null
echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"
$PY -m training_scripts aggregate --results results/finetune
grep -h -E "^(ok|FAILED) " "$LOGS"/*.log || true

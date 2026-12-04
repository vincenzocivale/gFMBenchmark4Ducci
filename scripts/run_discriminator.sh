#!/bin/bash
# Shuffle discrimination on hg38 (docs/shuffle.md, phase 1b): for every (k, cell) setting the network on the whole window
# (cnn), the same network on each cell alone (cnn-cell) and the linear control on longer words (kmer-linear).
# Three chains side by side on one GPU. Resumable: a finished run is skipped. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_discriminator.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python}
R=results/discriminator
LOGS=logs/discriminator_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS" "$R"
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
# name | k | cell | largest soft-masked fraction of a window (0 = repeat-free windows, 1 = any window) | jmax of the control
SETTINGS=(
  "k3_c64 3 64 0 8"
  "k4_c64 4 64 0 8"
  "k6_c256 6 256 0 10"
  "k4_c256 4 256 0 8"
  "k3_c64_anywin 3 64 1 8"
)
chain() {                                                  # $1 = model, $2 = steps, $3.. = extra options
  local model=$1 steps=$2; shift 2
  for s in "${SETTINGS[@]}"; do
    read -r name k cell rep jmax <<< "$s"
    $PY -m shuffle_pretrain train --model "$model" --k "$k" --cell "$cell" --max-repeat "$rep" --jmax "$jmax" \
        --steps "$steps" --workers 4 --out "$R/${model}_$name" "$@" || echo "FAILED ${model}_$name"
  done
}
chain cnn 50000 > "$LOGS/cnn.log" 2>&1 &
P1=$!
chain cnn-cell 50000 > "$LOGS/cnn-cell.log" 2>&1 &
P2=$!
chain kmer-linear 20000 --lr 0.001 > "$LOGS/kmer-linear.log" 2>&1 &
P3=$!
( while true; do                                           # progress: the last line of every chain
    for f in "$LOGS"/*.log; do echo "$(basename "$f" .log): $(grep -E '^step|best val_auc|FAILED' "$f" | tail -1)"; done; sleep 300
  done ) &
MON=$!
wait $P1 $P2 $P3
kill "$MON" 2>/dev/null
$PY -m shuffle_pretrain table "$R"
grep -h FAILED "$LOGS"/*.log || true

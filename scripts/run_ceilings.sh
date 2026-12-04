#!/bin/bash
# Shuffle ceilings (docs/shuffle.md): the nine configs of configs/ceilings, three queues side by side on one GPU
# (the models are small). Resumable: a finished (dataset, seed) JSON is skipped, so rerun the script after a stop or
# a failure and it continues. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_ceilings.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
C=configs/ceilings
LOGS=logs/ceilings_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS" results/ceilings
# most useful first in every queue: the reference and the two 64 bp cells, then the others
QUEUES=(
  "$C/cnn_real.yaml $C/cnn_k4_c256.yaml $C/cnn_k1_whole.yaml"
  "$C/cnn_k3_c64.yaml $C/cnn_k6_whole.yaml $C/cnn_k2_whole.yaml"
  "$C/cnn_k4_c64.yaml $C/cnn_k3_c16.yaml $C/cnn_k4_whole.yaml"
)
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
PIDS=()
for i in 0 1 2; do
  $PY -m training_scripts queue ${QUEUES[$i]} --results results/ceilings > "$LOGS/queue$i.log" 2>&1 &
  PIDS+=($!)
done
TOTAL=$((9 * 58))
( while true; do                                           # progress: finished (dataset, seed) results
    echo "step $(ls results/ceilings/*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"; sleep 300
  done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done        # a failed configuration is logged by its queue and skipped
kill "$MON" 2>/dev/null
echo "step $(ls results/ceilings/*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"
$PY -m training_scripts aggregate --results results/ceilings
$PY scripts/ceiling_table.py results/ceilings
grep -h -E "^(ok|FAILED) " "$LOGS"/queue*.log || true

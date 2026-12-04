#!/bin/bash
# Two-stream model (configs/twostream/): the two configs as two queues side by side on one GPU, then the tables.
# Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_twostream.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
C=configs/twostream
LOGS=logs/twostream_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS" results/twostream
QUEUES=("$C/ts_k4_w64.yaml" "$C/ts_w16-64-256.yaml")
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
PIDS=()
for i in 0 1; do
  $PY -m training_scripts queue ${QUEUES[$i]} --results results/twostream > "$LOGS/queue$i.log" 2>&1 &
  PIDS+=($!)
done
TOTAL=$((2 * 58))
( while true; do
    echo "step $(ls results/twostream/ts_*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"; sleep 300
  done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
kill "$MON" 2>/dev/null
echo "step $(ls results/twostream/ts_*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"
$PY -m training_scripts aggregate --results results/twostream
grep -h -E "^(ok|FAILED) " "$LOGS"/queue*.log || true

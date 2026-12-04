#!/bin/bash
# Shuffle ceilings, second part (docs/shuffle.md): the six SLKT models matched to the shuffles (configs/ceilings/slkt_*),
# two queues side by side on one GPU, then the tables again. Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_ceilings_slkt.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
C=configs/ceilings
LOGS=logs/ceilings_slkt_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS" results/ceilings
QUEUES=(
  "$C/slkt_k3_c64.yaml $C/slkt_k4_c256.yaml $C/slkt_k6_whole.yaml"
  "$C/slkt_k4_c64.yaml $C/slkt_k3_c16.yaml $C/slkt_k4_whole.yaml"
)
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
PIDS=()
for i in 0 1; do
  $PY -m training_scripts queue ${QUEUES[$i]} --results results/ceilings > "$LOGS/queue$i.log" 2>&1 &
  PIDS+=($!)
done
TOTAL=$((6 * 58))
( while true; do
    echo "step $(ls results/ceilings/slkt_*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"; sleep 300
  done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
kill "$MON" 2>/dev/null
echo "step $(ls results/ceilings/slkt_*/*__s*.json 2>/dev/null | wc -l)/$TOTAL  $(date '+%F %H:%M')"
$PY -m training_scripts aggregate --results results/ceilings
$PY scripts/ceiling_table.py results/ceilings
grep -h -E "^(ok|FAILED) " "$LOGS"/queue*.log || true

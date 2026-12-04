#!/bin/bash
# Few-label regime (--fit-rows): CNN L4 from scratch, from the shuffle discriminator and from the MLM checkpoint
# (configs/finetune), trained on 500 and on 5000 fit rows per dataset; three chains side by side (one per config, each
# N = 500 then 5000), then the tables. Resumable (val skips finished JSONs); a config whose checkpoint does not exist
# is skipped. Batches of 32 rows here (the benchmark protocol uses 256): with 500 rows and batches of 256 an epoch is 2
# steps, and the minimum of 3000 steps would mean 1500 epochs with a validation pass each (25 minutes per dataset).
# Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_fewlabels.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
NS="500 5000"
LOGS=logs/fewlabels_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
chain() {  # one config: N = 500, then 5000
  for n in $NS; do
    $PY -m training_scripts val --config "$1" --fit-rows "$n" --bs 32 --out "results/fewlabels/fit$n/$(basename "$1" .yaml)"
  done
}
PIDS=(); N=0
for cfg in configs/finetune/*.yaml; do
  ck=$(sed -n 's/^init_from: *//p' "$cfg")
  if [ -n "$ck" ] && [ ! -f "$ck" ]; then echo "skipped $cfg: no checkpoint $ck"; continue; fi
  chain "$cfg" > "$LOGS/$(basename "$cfg" .yaml).log" 2>&1 &
  PIDS+=($!); N=$((N + 1))
done
TOTAL=$((N * 2 * 58))
done_n() { ls results/fewlabels/fit*/*/*__s*.json 2>/dev/null | wc -l; }
( while true; do echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
kill "$MON" 2>/dev/null
echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"
for n in $NS; do $PY -m training_scripts aggregate --results results/fewlabels/fit$n; done

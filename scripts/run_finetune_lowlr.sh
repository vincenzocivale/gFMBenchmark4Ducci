#!/bin/bash
# Fine-tuning with a lower learning rate (docs/shuffle.md, "Twin comparison"). The benchmark protocol trains everything at
# a constant 1e-3, which is high for a pretrained encoder and may erase what it learned; here the three configs of
# configs/finetune (random weights, shuffle discriminator, masked twin) are trained at LR (default 1e-4), the same for
# all three, on all labels and on 500 and 5000 labels (batches of 32 rows for the few-label runs, as in
# run_fewlabels.sh). One chain per config, side by side. Resumable; a config
# whose checkpoint does not exist is skipped. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python LR=1e-4 bash scripts/run_finetune_lowlr.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
LR=${LR:-1e-4}
TAG=lr$LR
LOGS=logs/finetune_${TAG}_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
chain() {                                                  # one config: 500 labels, 5000 labels, all labels
  local name; name=$(basename "$1" .yaml)
  for n in 500 5000; do
    $PY -m training_scripts val --config "$1" --lr "$LR" --fit-rows "$n" --bs 32 --out "results/fewlabels_$TAG/fit$n/$name"
  done
  $PY -m training_scripts val --config "$1" --lr "$LR" --out "results/finetune_$TAG/$name"
}
PIDS=(); N=0
for cfg in configs/finetune/*.yaml; do
  ck=$(sed -n 's/^init_from: *//p' "$cfg")
  if [ -n "$ck" ] && [ ! -f "$ck" ]; then echo "skipped $cfg: no checkpoint $ck"; continue; fi
  chain "$cfg" > "$LOGS/$(basename "$cfg" .yaml).log" 2>&1 &
  PIDS+=($!); N=$((N + 1))
done
TOTAL=$((N * 3 * 58))
done_n() { ls results/fewlabels_$TAG/fit*/*/*__s*.json results/finetune_$TAG/*/*__s*.json 2>/dev/null | wc -l | tr -d ' '; }
( while true; do echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
kill "$MON" 2>/dev/null
echo "step $(done_n)/$TOTAL  $(date '+%F %H:%M')"
PYTHON=$PY bash scripts/report.sh

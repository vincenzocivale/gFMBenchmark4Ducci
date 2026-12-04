#!/bin/bash
# Run a list of `val` configs spread over several GPUs, a few queues per GPU (the models are small). Resumable: a
# finished (dataset, seed) JSON is skipped, so rerun the same command after a stop. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_configs.sh <GPUs, e.g. 2,3> <queues per GPU> <config> [<config> ...]
# The configs are dealt to the queues in the order given, so the first ones start first. Each config writes where its
# `out:` line says. At the end: aggregate and tables of every results folder the configs wrote to, then results/REPORT.md.
set -u
IFS=, read -r -a GPUS <<< "$1"
PER=$2
shift 2
export PYTHONNOUSERSITE=1 PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python}
NQ=$(( ${#GPUS[@]} * PER ))
LOGS=logs/configs_$(date +%Y%m%d_%H%M)
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
declare -a Q
i=0
for c in "$@"; do Q[$((i % NQ))]+="$c "; i=$((i + 1)); done
ROOTS=$(for c in "$@"; do grep -E '^out:' "$c" | sed 's/^out: *//; s|/[^/]*$||'; done | sort -u)
TOTAL=$(( $# * 58 ))
count() { for r in $ROOTS; do ls "$r"/*/*__s*.json 2>/dev/null; done | wc -l | tr -d ' '; }
PIDS=()
for q in $(seq 0 $((NQ - 1))); do
  [ -n "${Q[$q]:-}" ] || continue
  g=${GPUS[$((q % ${#GPUS[@]}))]}
  echo "queue $q on GPU $g: ${Q[$q]}"
  CUDA_VISIBLE_DEVICES=$g $PY -m training_scripts queue ${Q[$q]} --results "$LOGS" > "$LOGS/queue${q}_gpu$g.log" 2>&1 &
  PIDS+=($!)
done
( while true; do echo "step $(count)/$TOTAL  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done          # a failed configuration is logged by its queue and skipped
kill "$MON" 2>/dev/null
echo "step $(count)/$TOTAL  $(date '+%F %H:%M')"
for r in $ROOTS; do $PY -m training_scripts aggregate --results "$r" > /dev/null 2>&1; done
PYTHON=$PY bash scripts/report.sh
grep -h -E "^(ok|FAILED) " "$LOGS"/queue*.log || true

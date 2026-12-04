#!/bin/bash
# The two objectives summed (joint-base: hidden bases predicted + shuffled segments detected, on the same network and
# U-shaped decoder; docs/shuffle.md) next to the masked objective alone (mlm-base) on the same machine: two pretraining
# runs of 50k steps, then their probes. The fine-tuning of these checkpoints is done by whatever runs the fine-tuning
# scripts afterwards (scripts/night_sweep.sh does): they pick up every config of configs/finetune whose checkpoint exists.
# While a run trains, its folder name starts with "_". Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_joint.sh [GPUs, e.g. 2,3; default 0]
set -u
IFS=, read -r -a GPUS <<< "${1:-0}"
N=${#GPUS[@]}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${GPUS[0]} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHON=${PYTHON:-python}
D=results/discriminator
P=results/probes
mkdir -p logs
pretrain() {                                               # $1 = GPU, $2 = name, then the options of the run
  local gpu=$1 name=$2; shift 2
  [ -f $D/$name/model.pt ] && return 0
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON -m shuffle_pretrain train --steps 50000 --workers 4 --out $D/_${name}_running "$@" > logs/pretrain_$name.log 2>&1
  grep -q '"final"' $D/_${name}_running/metrics.json 2>/dev/null && mv $D/_${name}_running $D/$name
}
pretrain "${GPUS[0]}" joint-base_k4_seg --model joint-base --k 4 --segments 32 256 --mask-rate 0.15 &
P1=$!
pretrain "${GPUS[$((1 % N))]}" mlm_base_r15 --model mlm-base --mask-rate 0.15 &
P2=$!
( while true; do sleep 300; for n in joint-base_k4_seg mlm_base_r15; do echo "$n: $(grep -E '^step|best validation' logs/pretrain_$n.log 2>/dev/null | tail -1)"; done; done ) &
MON=$!
wait $P1 $P2
kill "$MON" 2>/dev/null
$PYTHON -m shuffle_pretrain table $D
for n in joint-base_k4_seg mlm_base_r15; do
  [ -f $D/$n/model.pt ] || { echo "FAILED pretraining of $n"; continue; }
  echo "== probe of $n  $(date '+%F %H:%M')"
  $PYTHON -m shuffle_pretrain.probe --ckpt $D/$n/model.pt --out $P/$n > logs/probe_$n.log 2>&1 || echo "FAILED probe of $n"
done
$PYTHON -m shuffle_pretrain.probe compare $(ls -d $P/*/ | tr '\n' ' ')
echo "== done  $(date '+%F %H:%M')"

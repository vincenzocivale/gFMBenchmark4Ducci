#!/bin/bash
# The shuffle discriminator at nucleotide resolution (cnn-base: U-shaped decoder, one logit per base; docs/shuffle.md):
# three pretraining runs side by side (k3 on 64 bp cells, comparable with cnn_k3_c64; k3 and k4 on free segments of 32 to
# 256 bp with labels per base), then their probes, and, when the chains that fine-tune the other encoders have finished,
# the same fine-tuning for them. While a run trains, its folder name starts with "_", so that no fine-tuning starts from
# an unfinished checkpoint. Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_base_decoder.sh [GPUs, e.g. 2,3; default 0]
# With several GPUs the three pretraining runs are spread over them; everything after uses the first one. Each
# pretraining run needs about 4 GB of GPU memory: on a GPU that is nearly full they fail at once with out-of-memory.
set -u
IFS=, read -r -a GPUS <<< "${1:-0}"
GPU=${GPUS[0]}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHON=${PYTHON:-python}
D=results/discriminator
P=results/probes
mkdir -p logs
pretrain() {                                               # $1 = GPU, $2 = name, then the options of the run
  local gpu=$1 name=$2; shift 2
  [ -f $D/$name/model.pt ] && return 0
  CUDA_VISIBLE_DEVICES=$gpu $PYTHON -m shuffle_pretrain train --model cnn-base --steps 50000 --workers 4 --out $D/_${name}_running "$@" > logs/pretrain_$name.log 2>&1
  grep -q '"final"' $D/_${name}_running/metrics.json 2>/dev/null && mv $D/_${name}_running $D/$name
}
N=${#GPUS[@]}
pretrain "${GPUS[0]}" cnn-base_k3_c64 --k 3 --cell 64 &
P1=$!
pretrain "${GPUS[$((1 % N))]}" cnn-base_k3_seg --k 3 --segments 32 256 &
P2=$!
pretrain "${GPUS[$((2 % N))]}" cnn-base_k4_seg --k 4 --segments 32 256 &
P3=$!
( while true; do sleep 300; for n in cnn-base_k3_c64 cnn-base_k3_seg cnn-base_k4_seg; do echo "$n: $(grep -E '^step|best validation' logs/pretrain_$n.log 2>/dev/null | tail -1)"; done; done ) &
MON=$!
wait $P1 $P2 $P3
kill "$MON" 2>/dev/null
$PYTHON -m shuffle_pretrain table $D
for n in cnn-base_k3_c64 cnn-base_k3_seg cnn-base_k4_seg; do
  [ -f $D/$n/model.pt ] || { echo "FAILED pretraining of $n"; continue; }
  echo "== probe of $n  $(date '+%F %H:%M')"
  $PYTHON -m shuffle_pretrain.probe --ckpt $D/$n/model.pt --out $P/$n > logs/probe_$n.log 2>&1 || echo "FAILED probe of $n"
done
$PYTHON -m shuffle_pretrain.probe compare $(ls -d $P/*/ | tr '\n' ' ')
while tmux has-session -t vc-kmer-attention-EXP-023 2>/dev/null || tmux has-session -t vc-kmer-attention-EXP-024 2>/dev/null \
   || tmux has-session -t vc-kmer-attention-EXP-026 2>/dev/null; do
  echo "waiting for the fine-tuning chains of the other encoders (EXP-023, EXP-024, EXP-026)  $(date '+%F %H:%M')"; sleep 600
done
echo "== fine-tuning of the cnn-base checkpoints (the finished runs of the other configs are skipped)  $(date '+%F %H:%M')"
LR=1e-4 bash scripts/run_finetune_lowlr.sh "$GPU"
bash scripts/run_finetune.sh "$GPU"
bash scripts/run_fewlabels.sh "$GPU"
bash scripts/report.sh
echo "== done  $(date '+%F %H:%M')"

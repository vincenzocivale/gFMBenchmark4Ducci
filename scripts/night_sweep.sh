#!/bin/bash
# Safety net for an unattended night. When every other run of ours on this machine has ended, run the resumable scripts
# once more (they redo only what is missing, for example a dataset that failed with out-of-memory), rerun with another
# seed the runs stuck at MCC 0, and rebuild results/REPORT.md. Launch it inside tmux (system/tools/launch does).
# Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/night_sweep.sh ekko|dune [GPUs, default 0]
set -u
ROLE=$1
GPUS=${2:-0}
GPU=${GPUS%%,*}
export PYTHON=${PYTHON:-python}
ME=$(tmux display-message -p '#S' 2>/dev/null || echo none)
while tmux ls 2>/dev/null | grep "^vc-kmer-attention-EXP" | grep -qv "^$ME:"; do
  echo "waiting for the other runs to end  $(date '+%F %H:%M')"; sleep 600
done
echo "== sweep on $ROLE  $(date '+%F %H:%M')"
if [ "$ROLE" = dune ]; then
  C=configs/ceilings
  bash scripts/run_configs.sh "$GPUS" 3 $C/cnn_real.yaml $C/cnn_k3_c64.yaml $C/cnn_k4_c64.yaml $C/cnn_k4_c256.yaml $C/cnn_k6_whole.yaml \
    $C/cnn_k3_c16.yaml $C/cnn_k1_whole.yaml $C/cnn_k2_whole.yaml $C/cnn_k4_whole.yaml $C/slkt_k3_c64.yaml $C/slkt_k4_c64.yaml \
    $C/slkt_k4_c256.yaml $C/slkt_k3_c16.yaml $C/slkt_k6_whole.yaml $C/slkt_k4_whole.yaml configs/twostream/ts_k4_w64.yaml \
    configs/twostream/ts_w16-64-256.yaml
  bash scripts/run_base_decoder.sh "$GPUS"
else
  bash scripts/run_twin_eval.sh "$GPU"
  LR=1e-4 bash scripts/run_finetune_lowlr.sh "$GPU"
  bash scripts/run_mlm_base.sh "$GPU"
fi
for d in results/ceilings results/twostream results/finetune results/finetune_lr* results/fewlabels/fit* results/fewlabels_lr*/fit*; do
  [ -d "$d" ] && bash scripts/rerun_stuck.sh "$d" "$GPU"
done
bash scripts/report.sh
echo "== sweep done  $(date '+%F %H:%M')"

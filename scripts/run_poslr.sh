#!/bin/bash
# Few labels, position-sensitive collapse check (journal 2026-12-05): 500 labels, head at lr 1e-3 and the rest at 1e-4
# (--encoder-lr-mult 0.1) for pretrained encoders, and random weights at uniform 1e-3 and with the same split rates.
# Batches of 32 as in run_fewlabels.sh. One chain per config. Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_poslr.sh [GPU, default 0] [configs...]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4
PY=${PYTHON:-python}; shift || true
CFGS=${@:-configs/finetune/cnn_L4_random.yaml configs/finetune/cnn_L4_joint_k4_seg.yaml configs/finetune/cnn_L4_mlm_base.yaml configs/finetune/cnn_L4_shuffle_seg_k3.yaml}
LOGS=logs/poslr_$(date +%Y%m%d_%H%M); mkdir -p "$LOGS"
for cfg in $CFGS; do
  ck=$(sed -n 's/^init_from: *//p' "$cfg"); [ -n "$ck" ] && [ ! -f "$ck" ] && { echo "skipped $cfg"; continue; }
  name=$(basename "$cfg" .yaml)
  ( $PY -m training_scripts val --config "$cfg" --fit-rows 500 --bs 32 --lr 1e-3 --encoder-lr-mult 0.1 --out results/fewlabels_poslr/fit500/$name
    [ -z "$ck" ] && $PY -m training_scripts val --config "$cfg" --fit-rows 500 --bs 32 --lr 1e-3 --out results/fewlabels_poslr/fit500/${name}_lr1e-3
  ) > "$LOGS/$name.log" 2>&1 &
done
( while true; do echo "step $(ls results/fewlabels_poslr/fit500/*/*__s*.json 2>/dev/null | wc -l)/290  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!; wait $(jobs -p | grep -v $MON) 2>/dev/null; kill $MON 2>/dev/null
$PY scripts/compare_runs.py results/fewlabels_poslr/fit500/cnn_L4_random $(ls -d results/fewlabels_poslr/fit500/*/ | grep -v "cnn_L4_random/$") --out results/fewlabels_poslr/fit500

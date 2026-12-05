#!/bin/bash
# Fix 2 of the position collapse (journal 2026-12-05), started only if fix 1 (centre pooling) is not enough: waits for
# results/fewlabels_poslr_centre/fit500 to be complete, then, if on splice and regulatory_region_type the pretrained
# encoders stay more than 0.05 MCC below random weights on average, runs `cnndual` (pretrained copy + fresh copy,
# --pool cls+centre, head and fresh copy at 1e-3, pretrained copy at 1e-4) with 500 labels for joint k4 and mlm-base.
# Usage, from the repo root:  PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_dual_if_needed.sh [GPU, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=4
PY=${PYTHON:-python}
C=results/fewlabels_poslr_centre/fit500
done_n() { ls $C/cnn_L4_random/*.json $C/cnn_L4_joint_k4_seg/*.json $C/cnn_L4_mlm_base/*.json 2>/dev/null | wc -l; }
until [ "$(done_n)" -ge 174 ]; do echo "waiting for fix 1: $(done_n)/174  $(date '+%F %H:%M')"; sleep 600; done
GAP=$($PY - "$C" <<'P'
import json, sys
c = sys.argv[1]
ds = ["splice__donors", "splice__acceptors", "splice__splice_site_type_NT", "splice__splice_site_type_DNABERT", "genomic_benchmark__regulatory_region_type"]
m = lambda r, d: json.load(open(f"{c}/{r}/{d}__s42.json"))["val_MCC"]
gaps = [m("cnn_L4_random", d) - max(m("cnn_L4_joint_k4_seg", d), m("cnn_L4_mlm_base", d)) for d in ds]
print(f"{sum(gaps) / len(gaps):.4f}")
P
)
echo "fix 1: random minus best pretrained on the position-sensitive datasets = $GAP"
if ! $PY -c "import sys; sys.exit(0 if $GAP > 0.05 else 1)"; then echo "fix 1 is enough: fix 2 not run"; exit 0; fi
echo "== fix 2: cnndual  $(date '+%F %H:%M')"
for cfg in cnn_L4_joint_k4_seg cnn_L4_mlm_base; do
  $PY -m training_scripts val --config configs/finetune/$cfg.yaml --model cnndual --fit-rows 500 --bs 32 --lr 1e-3 \
      --encoder-lr-mult 0.1 --pool cls+centre --out results/fewlabels_dual/fit500/$cfg > logs/dual_$cfg.log 2>&1 &
done
( while true; do echo "step $(ls results/fewlabels_dual/fit500/*/*.json 2>/dev/null | wc -l)/116  $(date '+%F %H:%M')"; sleep 300; done ) &
MON=$!
wait $(jobs -p | grep -v "^$MON$") 2>/dev/null
kill $MON 2>/dev/null
$PY scripts/compare_runs.py $C/cnn_L4_random results/fewlabels_dual/fit500/cnn_L4_joint_k4_seg results/fewlabels_dual/fit500/cnn_L4_mlm_base \
    $C/cnn_L4_joint_k4_seg $C/cnn_L4_mlm_base --out results/fewlabels_dual/fit500

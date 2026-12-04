#!/bin/bash
# First small comparison of the two pretraining objectives (docs/shuffle.md, "Twin comparison"): random weights, the
# k3/64 bp shuffle discriminator and its masked twin, compared by (1) frozen probes over 6-mer features, (2) fine-tuning
# on all labels, (3) fine-tuning on 500 and 5000 labels, then (4) probes of the other discriminators and results/REPORT.md.
# Waits for the two checkpoints. Resumable: rerun it and it continues. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_twin_eval.sh [GPU index, default 0]
set -u
GPU=${1:-0}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHON=${PYTHON:-python}
D=results/discriminator
P=results/probes
finished() { [ -f "$1/metrics.json" ] && grep -q '"final"' "$1/metrics.json"; }
until finished $D/cnn_k3_c64 && finished $D/mlm_r30; do
  echo "waiting for the checkpoints of cnn_k3_c64 and mlm_r30  $(date '+%F %H:%M')"; sleep 300
done
mkdir -p $P logs

echo "== 1. frozen probes over 6-mer features  $(date '+%F %H:%M')"
$PYTHON -m shuffle_pretrain.probe --random-init --out $P/random > logs/probe_random.log 2>&1 &
P1=$!
$PYTHON -m shuffle_pretrain.probe --ckpt $D/cnn_k3_c64/model.pt --out $P/shuffle_k3_c64 > logs/probe_shuffle_k3_c64.log 2>&1 &
P2=$!
$PYTHON -m shuffle_pretrain.probe --ckpt $D/mlm_r30/model.pt --out $P/mlm_r30 > logs/probe_mlm_r30.log 2>&1 &
P3=$!
( while true; do sleep 300; for f in logs/probe_*.log; do echo "$(basename "$f" .log): $(grep -E '^step' "$f" | tail -1)"; done; done ) &
MON=$!
wait $P1 $P2 $P3
kill "$MON" 2>/dev/null
$PYTHON -m shuffle_pretrain.probe compare $P/random $P/shuffle_k3_c64 $P/mlm_r30 || echo "FAILED probe compare"

echo "== 2. fine-tuning on all labels  $(date '+%F %H:%M')"
bash scripts/run_finetune.sh "$GPU"

if [ -f scripts/run_fewlabels.sh ]; then
  echo "== 3. fine-tuning on 500 and 5000 labels  $(date '+%F %H:%M')"
  bash scripts/run_fewlabels.sh "$GPU"
fi
echo "== 4. frozen probes of the other shuffle discriminators that have finished  $(date '+%F %H:%M')"
for n in cnn_k4_c64 cnn_k6_c256 cnn_k4_c256 cnn_k3_c64_anywin; do
  if finished $D/$n; then
    echo "probe of $n"
    $PYTHON -m shuffle_pretrain.probe --ckpt $D/$n/model.pt --out $P/shuffle_${n#cnn_} > logs/probe_shuffle_${n#cnn_}.log 2>&1 || echo "FAILED probe of $n"
  else
    echo "$n has not finished: no probe"
  fi
done
$PYTHON -m shuffle_pretrain.probe compare $(ls -d $P/*/ | tr '\n' ' ') || echo "FAILED probe compare"
bash scripts/report.sh
echo "== done  $(date '+%F %H:%M')"

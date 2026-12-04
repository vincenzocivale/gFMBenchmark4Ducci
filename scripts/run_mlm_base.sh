#!/bin/bash
# The masked objective at nucleotide resolution (mlm-base) as a further comparator of the twin comparison
# (docs/shuffle.md): train it like the other encoders (same network, windows, steps), probe it, and, when the chains
# that fine-tune the other encoders have finished, run the same fine-tuning for it. While it trains, its folder has
# another name, so that no fine-tuning starts from an unfinished checkpoint. Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_mlm_base.sh [GPU index, default 0]
set -u
GPU=${1:-0}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHON=${PYTHON:-python}
D=results/discriminator
P=results/probes
mkdir -p logs
if [ ! -f $D/mlm_base_r15/model.pt ]; then
  $PYTHON -m shuffle_pretrain train --model mlm-base --mask-rate 0.15 --steps 50000 --workers 4 --out $D/_mlm_base_r15_running
  grep -q '"final"' $D/_mlm_base_r15_running/metrics.json 2>/dev/null && mv $D/_mlm_base_r15_running $D/mlm_base_r15
fi
[ -f $D/mlm_base_r15/model.pt ] || { echo "FAILED training of mlm_base_r15"; exit 1; }
echo "== probe of mlm_base_r15  $(date '+%F %H:%M')"
$PYTHON -m shuffle_pretrain.probe --ckpt $D/mlm_base_r15/model.pt --out $P/mlm_base_r15 > logs/probe_mlm_base_r15.log 2>&1 || echo "FAILED probe of mlm_base_r15"
$PYTHON -m shuffle_pretrain.probe compare $(ls -d $P/*/ | tr '\n' ' ')
while tmux has-session -t vc-kmer-attention-EXP-023 2>/dev/null || tmux has-session -t vc-kmer-attention-EXP-024 2>/dev/null; do
  echo "waiting for the fine-tuning chains of the other encoders (EXP-023, EXP-024)  $(date '+%F %H:%M')"; sleep 600
done
echo "== fine-tuning of mlm_base_r15 (the finished runs of the other configs are skipped)  $(date '+%F %H:%M')"
LR=1e-4 bash scripts/run_finetune_lowlr.sh "$GPU"
bash scripts/run_finetune.sh "$GPU"
bash scripts/run_fewlabels.sh "$GPU"
bash scripts/report.sh
echo "== done  $(date '+%F %H:%M')"

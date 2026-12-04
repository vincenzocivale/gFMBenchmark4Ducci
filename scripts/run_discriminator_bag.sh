#!/bin/bash
# Shuffle discrimination on hg38, the non-linear control on longer words (kmer-bag) for the five settings of
# scripts/run_discriminator.sh. Resumable. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/run_discriminator_bag.sh [GPU index, default 0]
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${1:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python}
R=results/discriminator
# name | k | cell | largest soft-masked fraction of a window | jmax
for s in "k3_c64 3 64 0 8" "k4_c64 4 64 0 8" "k6_c256 6 256 0 10" "k4_c256 4 256 0 8" "k3_c64_anywin 3 64 1 8"; do
  read -r name k cell rep jmax <<< "$s"
  $PY -m shuffle_pretrain train --model kmer-bag --k "$k" --cell "$cell" --max-repeat "$rep" --jmax "$jmax" \
      --steps 30000 --lr 0.001 --workers 4 --out "$R/kmer-bag_$name" || echo "FAILED kmer-bag_$name"
done
$PY -m shuffle_pretrain table "$R"

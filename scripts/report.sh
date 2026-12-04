#!/bin/bash
# Rebuild every table from the results on disk and collect them in results/REPORT.md (finished and unfinished runs alike;
# each table says how many datasets it covers). Safe to run while jobs are running. From the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/report.sh
set -u
export PYTHONNOUSERSITE=1 PYTHONPATH=src
PY=${PYTHON:-python}
OUT=results/REPORT.md
A=data/genome/annot/annot_blocks.npz
{
  echo "# Results on disk, $(date '+%F %H:%M') machine time, commit $(git rev-parse --short HEAD)"
  echo; echo "How to read every table: docs/shuffle.md. One seed everywhere: provisional."
  echo; echo "## 1. Shuffle ceilings (R6, R6b)"; echo
  if ls results/ceilings/cnn_real/*__s*.json >/dev/null 2>&1; then
    $PY scripts/ceiling_table.py results/ceilings >/dev/null 2>&1; sed -n '3,$p' results/ceilings/ceilings.md
  else echo "no result of the run on real sequences (cnn_real) yet"; fi
  echo; echo "## 2. Shuffle discrimination on hg38 (R7)"; echo
  $PY -m shuffle_pretrain table results/discriminator 2>/dev/null || echo "no run yet"
  for d in results/discriminator/cnn_*/; do
    [ -f "$d/val_scores.npz" ] && [ -f "$A" ] || continue
    $PY -m shuffle_pretrain.annotate analyse --scores "$d/val_scores.npz" --annot "$A" --out "$d/annotation" >/dev/null 2>&1 \
      && { echo; echo "### AUROC by annotation, $(basename "$d")"; echo; sed -n '/cells: all/,/^$/p' "$d/annotation/by_annotation.md" | sed '1,2d'; \
           sed -n '/^| class/,/^$/p' "$d/annotation/by_annotation.md" | head -13; }
  done
  echo; echo "## 3. Two-stream model (R8)"; echo
  if ls results/twostream/*/*__s*.json >/dev/null 2>&1; then
    echo "Reference: the CNN on real sequences of the ceilings (same protocol and seed); then the matched SLKT k4/64 bp if it exists."; echo
    $PY scripts/compare_runs.py results/ceilings/cnn_real $(ls -d results/ceilings/slkt_k4_c64 2>/dev/null) results/twostream/*/ --out results/twostream 2>&1
  else echo "no result yet"; fi
  echo; echo "## 4. Twin comparison (R9a): frozen probes over 6-mer features"; echo
  if ls results/probes/*/probe.csv >/dev/null 2>&1; then $PY -m shuffle_pretrain.probe compare results/probes/*/ 2>/dev/null; else echo "no finished probe run yet"; fi
  if ls results/probes/*/*.json >/dev/null 2>&1; then
    echo; echo "### Every encoder with results, on the datasets all of them have done (per layer, then by benchmark category)"; echo; echo '```'
    $PY scripts/probe_interim.py results/probes 2>&1
    echo '```'
  fi
  echo; echo "## 5. Twin comparison: fine-tuning, all labels"; echo
  if ls results/finetune/cnn_L4_random/*__s*.json >/dev/null 2>&1; then
    $PY scripts/compare_runs.py results/finetune/cnn_L4_random $(ls -d results/finetune/*/ | grep -v cnn_L4_random) --out results/finetune 2>&1
  else echo "no result of the random-weights run yet"; fi
  for n in 500 5000; do
    echo; echo "## 6. Twin comparison: fine-tuning on $n labels"; echo
    if ls results/fewlabels/fit$n/cnn_L4_random/*__s*.json >/dev/null 2>&1; then
      $PY scripts/compare_runs.py results/fewlabels/fit$n/cnn_L4_random $(ls -d results/fewlabels/fit$n/*/ | grep -v cnn_L4_random) --out results/fewlabels/fit$n 2>&1
    else echo "no result of the random-weights run yet"; fi
  done
  for d in results/finetune_lr* results/fewlabels_lr*/fit*; do          # the lower learning-rate variant (run_finetune_lowlr.sh)
    [ -d "$d/cnn_L4_random" ] || continue
    echo; echo "## 7. Twin comparison at a lower learning rate: $d"; echo
    $PY scripts/compare_runs.py "$d/cnn_L4_random" $(ls -d "$d"/*/ | grep -v cnn_L4_random) --out "$d" 2>&1
  done
} > "$OUT" 2>&1
echo "written $OUT ($(wc -l < "$OUT") lines)"

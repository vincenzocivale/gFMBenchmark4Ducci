#!/bin/bash
# Rerun, with seed 43, every (run, dataset) of a results folder whose seed-42 model never left the initial plateau
# (validation MCC 0 at every epoch: best_epoch 0 and val_MCC 0; a known failure of the CNN + RoPE baseline). The result
# of seed 43 is written next to the stuck one; scripts/ceiling_table.py leaves stuck runs out of the means, so the dataset
# then counts with its seed-43 value. Run folders must be named like their config (configs/*/<folder>.yaml).
# Only for runs that are finished (no job writing in the folder). Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/rerun_stuck.sh [results/ceilings] [GPU index, default 0]
set -u
ROOT=${1:-results/ceilings}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${2:-0}
PY=${PYTHON:-python}
$PY - "$ROOT" <<'P' > /tmp/stuck_runs.txt
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*/*__s42.json")):
    j = json.loads(f.read_text())
    if j["val_MCC"] <= 0 and j["best_epoch"] == 0 and not f.with_name(f.name.replace("__s42", "__s43")).exists():
        print(f.parent.name, j["dataset"])
P
n=$(wc -l < /tmp/stuck_runs.txt); i=0
echo "$n stuck runs in $ROOT"
while read -r run dataset; do
  i=$((i + 1)); echo "step $i/$n $run $dataset"
  cfg=$(ls configs/*/"$run".yaml 2>/dev/null | head -1)
  [ -n "$cfg" ] || { echo "no config named $run.yaml: skipped"; continue; }
  $PY -m training_scripts val --config "$cfg" --datasets "$dataset" --seeds 43 --out "$ROOT/$run/_seed43" | grep -E "seed 43|Error" || true
  mv "$ROOT/$run/_seed43/"*__s43.json "$ROOT/$run/" 2>/dev/null; rm -rf "$ROOT/$run/_seed43"
done < /tmp/stuck_runs.txt
[ "$ROOT" = results/ceilings ] && $PY scripts/ceiling_table.py "$ROOT"

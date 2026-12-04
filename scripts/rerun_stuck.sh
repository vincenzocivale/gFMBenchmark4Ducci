#!/bin/bash
# Rerun, with seed 43, every (run, dataset) of a results folder whose seed-42 model never left the initial plateau
# (validation MCC 0 at every epoch: best_epoch 0 and val_MCC 0; a known failure of the CNN + RoPE baseline). The rerun
# uses exactly the options stored in the stuck run's JSON (learning rate, fit rows, init, shuffle, model ...), only the
# seed changes. The seed-43 result is written next to the stuck one; scripts/ceiling_table.py and
# scripts/compare_runs.py leave stuck runs out, so the dataset then counts with its seed-43 value.
# Only for folders no job is writing in. Usage, from the repo root:
#   PYTHON=~/envs/kmer-attention/bin/python bash scripts/rerun_stuck.sh [results/ceilings] [GPU index, default 0]
set -u
ROOT=${1:-results/ceilings}
export PYTHONNOUSERSITE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=${2:-0}
PY=${PYTHON:-python}
TMP=$(mktemp -d)
$PY - "$ROOT" "$TMP" <<'P' > "$TMP/list.txt"
import json, sys
from pathlib import Path
import yaml
root, tmp = Path(sys.argv[1]), Path(sys.argv[2])
drop = {"config", "datasets", "seeds", "out", "cmd", "dry_run"}
for i, f in enumerate(sorted(root.glob("*/*__s42.json"))):
    j = json.loads(f.read_text())
    if j["val_MCC"] <= 0 and j["best_epoch"] == 0 and not f.with_name(f.name.replace("__s42", "__s43")).exists():
        cfg = tmp / f"cfg{i}.yaml"
        cfg.write_text(yaml.safe_dump({k: v for k, v in j["config"].items() if k not in drop and v is not None}))
        print(f.parent, j["dataset"], cfg)
P
n=$(wc -l < "$TMP/list.txt" | tr -d ' '); i=0
echo "$n stuck runs in $ROOT"
while read -r run dataset cfg; do
  i=$((i + 1)); echo "step $i/$n $run $dataset"
  $PY -m training_scripts val --config "$cfg" --datasets "$dataset" --seeds 43 --out "$run/_seed43" 2>&1 | grep -E "seed 43|Error" || true
  mv "$run/_seed43/"*__s43.json "$run/" 2>/dev/null; rm -rf "$run/_seed43"
done < "$TMP/list.txt"
rm -rf "$TMP"
[ "$ROOT" = results/ceilings ] && $PY scripts/ceiling_table.py "$ROOT" > /dev/null
exit 0

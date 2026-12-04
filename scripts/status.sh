#!/bin/bash
# One screen on the state of the shuffle / two-stream runs on this machine. Read-only. From the repo root:
#   bash scripts/status.sh
count() { ls $1 2>/dev/null | wc -l | tr -d ' '; }
echo "== $(hostname)  $(date '+%F %H:%M') (ekko's clock is about 1 h ahead of the real time)"
echo "== tmux sessions of ours"; tmux ls 2>/dev/null | grep vc-kmer-attention || echo "none"
echo "== finished (dataset, seed) results"
folders() { ls -d $1 2>/dev/null | wc -l | tr -d ' '; }      # each run folder holds 58 results when finished
echo "ceilings, CNN on real + 8 shuffles : $(count 'results/ceilings/cnn_*/*__s*.json')/522"
echo "ceilings, matched SLKT             : $(count 'results/ceilings/slkt_*/*__s*.json')/348"
echo "two-stream                         : $(count 'results/twostream/*/*__s*.json')/116"
echo "fine-tuning 1e-3, all labels       : $(count 'results/finetune/*/*__s*.json') in $(folders 'results/finetune/*/') run folders"
echo "fine-tuning 1e-3, 500 / 5000 labels: $(count 'results/fewlabels/*/*/*__s*.json') in $(folders 'results/fewlabels/*/*/') run folders"
echo "fine-tuning 1e-4, all labels       : $(count 'results/finetune_lr*/*/*__s*.json') in $(folders 'results/finetune_lr*/*/') run folders"
echo "fine-tuning 1e-4, 500 / 5000 labels: $(count 'results/fewlabels_lr*/*/*/*__s*.json') in $(folders 'results/fewlabels_lr*/*/*/') run folders"
echo "paused processes of ours (state T) : $(ps -o stat= -u "$USER" | grep -c '^T')"
echo "probes (datasets done per encoder) : $(for d in results/probes/*/; do [ -d "$d" ] && echo -n "$(basename "$d") $(count "$d*.json")/58  "; done)"
echo "== pretraining runs (results/discriminator): finished / all"
echo "$(grep -l '"final"' results/discriminator/*/metrics.json 2>/dev/null | wc -l | tr -d ' ') / $(count 'results/discriminator/*/metrics.json')"
for f in results/discriminator/*/metrics.json; do
  [ -f "$f" ] || continue
  grep -q '"final"' "$f" || echo "running: $(basename "$(dirname "$f")")"
done
echo "== failures recorded in the logs"; grep -l -E "^FAILED|Traceback|out of memory" logs/*/*.log logs/*.log 2>/dev/null || echo "none"
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=', ' read -r p m; do echo "$(ps -o user= -p "$p" 2>/dev/null) pid $p $m"; done

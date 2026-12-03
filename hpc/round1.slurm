#!/bin/bash
# Round 1 of the configuration search (docs/param_optim_protocol.md, "Search spaces"), on one Leonardo Booster node:
# 10 SLKT window sets + 6 CNN stems (round 1 of each search; nothing here depends on another run's result).
# Round 2 (CNN variations on the best round-1 stem, SLKT fusions on the chosen window set) is a separate job.
#
# 4 independent queues, one per A100, no DDP: the models are small (~1M parameters), so each GPU trains its own runs.
# The configurations are split so that the 4 queues take about the same time (estimated cost, longest first).
# Restartable: `kmerbench val` skips every (dataset, seed) whose result JSON exists, so resubmitting this script after
# a timeout or a failure continues where it stopped.
#
# Before submitting: repo cloned on Leonardo, data copied (data/dna_foundation_benchmark, data/gue_plus; the split
# files are in git), env kmerbench installed (pip install -e '.[test]'). Submit from the repo root (SLURM does not
# create the folder of --output):  mkdir -p hpc/logs && sbatch hpc/round1.slurm
#SBATCH --job-name=kmerbench_round1
#SBATCH --account=IscrC_MIMIR
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=15:00:00
#SBATCH --output=hpc/logs/kmerbench1_%j.out
#SBATCH --error=hpc/logs/kmerbench1_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=t.ducci@student.unisi.it


export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate kmerbench
set -euo pipefail                                          # after the activation: the micromamba hook breaks under -u

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
STAMP=$(date +%Y%m%d_%H%M)
LOGS=hpc/logs/round1_$STAMP
mkdir -p "$LOGS" results

W=configs/window_search
C=configs/cnn_search
# estimated hours on an RTX 3070 Laptop in brackets; ~23 h per queue there, expected 2-3x faster on an A100
QUEUES=(
  "$C/1_simple_x8.yaml $W/7_w16-64-256.yaml $W/5_w16-256.yaml $W/3_w256.yaml"                           # 14 + 4.3 + 3.5 + 1.2
  "$C/4_ntv3_x8.yaml $W/9_w16-64-256-global.yaml $W/4_w16-64.yaml $W/6_w64-256.yaml $W/2_w64.yaml"      # 11 + 5 + 4.1 + 1.6 + 1.4
  "$C/2_simple_x32.yaml $C/6_ntv3_x128.yaml $W/8_w16-256-global.yaml $W/10_global.yaml"                 # 10.5 + 7.6 + 3.7 + 0.8
  "$C/3_simple_x128.yaml $C/5_ntv3_x32.yaml $W/1_w16.yaml"                                              # 9.8 + 9 + 3.2
)

# fail fast: environment, GPUs, data, and every configuration resolves (dry run, no training)
python -c "import torch, kmerbench; assert torch.cuda.device_count() == 4, torch.cuda.device_count()"
test -d data/dna_foundation_benchmark && test -d data/gue_plus
for q in "${QUEUES[@]}"; do for cfg in $q; do python -m training_scripts val --config "$cfg" --dry-run > /dev/null; done; done
git rev-parse HEAD > "$LOGS/commit.txt"; git status --short >> "$LOGS/commit.txt"
nvidia-smi > "$LOGS/nvidia-smi.txt"

PIDS=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -m training_scripts queue ${QUEUES[$i]} --results results > "$LOGS/gpu$i.log" 2>&1 &
  PIDS+=($!)
done
# GPU utilization every 5 min (to decide whether 2 queues per GPU would pay off in round 2)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 300 > "$LOGS/gpu_usage.csv" &
MON=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done          # a failed configuration is logged by the queue and skipped
kill "$MON" 2>/dev/null || true

python -m training_scripts aggregate --results results              # the queues also aggregate; this is the final table
grep -h -E "^(ok|FAILED) " "$LOGS"/gpu*.log || true

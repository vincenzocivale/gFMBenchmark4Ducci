#!/bin/bash
# Round 1, second part (docs/param_optim_protocol.md, "Learning-rate warmup"), on one Leonardo Booster node:
# the 6 CNN stems again, now with a 1000-step lr warmup (configs/cnn_search/*.yaml; without it many x32/x128 runs stayed
# at loss ln 2, results in results/protocol_checks/cnn_round1_no_warmup), and the global channel alone (10_global.yaml),
# which round1.slurm left at 14 of 58 datasets. The other 9 SLKT configurations of round 1 are complete and unchanged.
#
# 4 independent queues, one per A100, no DDP. Hours per configuration as measured on the A100 in round 1 in brackets;
# the queues are balanced on those (~11 h for the longest).
# Restartable: `val` skips every (dataset, seed) whose result JSON exists, so resubmitting continues where it stopped
# (the warmup runs write to new folders, *_warmup1000, so nothing from round 1 is reused by mistake).
#
# Submit from the repo root (SLURM does not create the folder of --output):  mkdir -p hpc/logs && sbatch hpc/round1b.slurm
#SBATCH --job-name=kmerbench_round1b
#SBATCH --account=IscrC_MIMIR
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=15:00:00
#SBATCH --output=hpc/logs/kmerbench1b_%j.out
#SBATCH --error=hpc/logs/kmerbench1b_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=t.ducci@student.unisi.it


export MAMBA_EXE="$HOME/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
micromamba activate kmerbench
set -euo pipefail                                          # after the activation: the micromamba hook breaks under -u

export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
STAMP=$(date +%Y%m%d_%H%M)
LOGS=hpc/logs/round1b_$STAMP
mkdir -p "$LOGS" results

W=configs/window_search
C=configs/cnn_search
QUEUES=(
  "$C/6_ntv3_x128.yaml $W/10_global.yaml"                 # 7.3 + ~1.1
  "$C/5_ntv3_x32.yaml"                                    # 6.5
  "$C/3_simple_x128.yaml $C/2_simple_x32.yaml"            # 5.9 + 5.3
  "$C/4_ntv3_x8.yaml $C/1_simple_x8.yaml"                 # 5.8 + 5.4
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

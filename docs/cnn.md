> Note (2026-11-29): the code moved into the `kmerbench` package (`src/kmerbench/`); paths and commands below name the old scripts, see README.md for the new ones.

# One-hot CNN baseline

A small supervised CNN on one-hot sequences, trained with the same protocol as the k-mer attention benchmark
([bench_supervised.py](../kmer_attention/bench_supervised.py)). The paper has the composition baselines (RF, linear
probe and MLP on k-mer frequencies), but no small model trained end-to-end on the raw sequence. This CNN fills that
gap: it is the baseline to beat for "a small supervised model".

## Model

```
sequence → one-hot (A, C, G, T, N) → Conv1d(5→128, k=15) → ReLU → Conv1d(128→128, k=5) → ReLU
         → Conv1d(128→128, k=5) → ReLU → masked global max over positions → Linear(128 → n_classes)
```

About 174k parameters (k-mer attention: 227k).

| Choice | Why |
|---|---|
| One-hot, 5 channels | no composition features: the model sees the raw sequence; N gets its own channel, any non-ACGT character maps to N |
| First kernel 15 bp | each filter acts as a motif detector (PWM-like, up to 15 bp), as in DeepBind-style models |
| Two conv of 5 bp on top | combine motifs, receptive field ≈ 23 bp; no intermediate pooling, so the padding mask stays exact |
| Global max pooling | "is the motif present anywhere", independent of position and sequence length; padding is 0 after ReLU and never wins the max |
| No dropout, BatchNorm or RC augmentation | plain baseline, same training recipe as k-mer attention |

## Protocol

Identical to the k-mer attention run, only the model changes: loader of genome-cgr-embedding, stratified 10% of train
for early stopping on validation MCC (patience 10, max 100 epochs), AdamW lr 1e-3 weight decay 0.01, batch 256,
seed 42, test evaluated once. Baselines from `camera_ready/` of genome-cgr-embedding, plus the k-mer attention MCC
(`--kmeratt`).

## Run

From the repo root:

```bash
python baseline_cnn/bench_cnn.py \
  --cgr-root /path/to/genome-cgr-embedding \
  --data-root /path/to/genome-cgr-embedding/data/dna_foundation_benchmark \
  --out results/baseline_cnn_s42
```

On hal the defaults already point to the right paths. One JSON per dataset (resumable), then `summary.csv` (per
dataset) and `comparison.csv` (mean ΔMCC, wins, paired Wilcoxon against every baseline, k-mer attention included).
For more seeds: `--seed 43 --out results/baseline_cnn_s43`.

## Results

Run on 2026-11-27 on an RTX 3070 Laptop (8 GB), seed 42: 95 min for the 57 datasets. Data from
[hfeng3/dna_foundation_benchmark_dataset](https://huggingface.co/datasets/hfeng3/dna_foundation_benchmark_dataset)
(`data_processed.zip`, only the `train.csv`/`test.csv` files, extracted to `data/dna_foundation_benchmark/`, git-ignored).
[`summary.csv`](../results/baseline_cnn_s42/summary.csv), [`comparison.csv`](../results/baseline_cnn_s42/comparison.csv).

CNN mean test MCC **0.595** (n=57). Paired Wilcoxon over the 57 datasets:

| vs | baseline mean MCC | mean ΔMCC | wins | p |
|---|---|---|---|---|
| k-mer attention | 0.511 | +0.084 | 42/57 | 2.8e-6 |
| MLP 6-mer | 0.529 | +0.066 | 42/57 | 7.9e-6 |
| RF NTv3 | 0.562 | +0.033 | 29/57 | 0.45 |
| MLP NTv3 | 0.598 | −0.003 | 21/57 | 0.55 |

- Level with frozen NTv3-650M + MLP with about 1/3700 of the parameters (174k vs 650M).
- Strongest on short sequences (< 120 bp, n=23: 0.590 vs 0.486 NTv3 MLP), above all `deep4mc` (+0.22 to +0.36 over
  NTv3 MLP on every set): the exact sequence around the site matters, and composition features drop it.
- Weakest on `splice` (0.459 vs 0.713 NTv3 MLP) and on long sequences (≥ 400 bp, n=21: 0.565 vs 0.656): global max
  pooling discards the position of the motif.
- `iDHS-EL/DNase_I` gives MCC 0 (AUROC 0.73): 711 training sequences make 3 steps per epoch at batch 256, the model
  predicts the majority class (72%) in the first epochs, validation MCC stays 0 and early stopping ends the run at
  epoch 11. Protocol artefact, not rerun; without this dataset the mean is 0.606.

## Possible variants

Dropout before the head, reverse-complement augmentation, dilated convolutions for long sequences
(`genomic_benchmark/enhancer_ensembl`, `virus/covid_variants`).

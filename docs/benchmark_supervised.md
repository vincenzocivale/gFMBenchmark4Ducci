> Note (2026-11-29): the code moved into the `kmerbench` package (`src/kmerbench/`); paths and commands below name the old scripts, see README.md for the new ones.

# Supervised k-mer attention on the k-mer DNA benchmark

Comparison of k-mer attention with 6-mer frequencies and DNA foundation models on the 57 classification datasets used in
"What DNA Foundation Models Learn Beyond Sequence Composition" (DNA Foundation Models Benchmark, Feng et al. 2025,
official train/test splits). Run on 2026-11-22.

## Protocol

| | k-mer attention (this run) | RF probe (paper) | MLP probe (paper) |
|---|---|---|---|
| Features | learned end-to-end, one model per dataset | frozen: global 6-mer frequencies, or FM embedding (mean pooled) | same frozen features |
| Classifier | linear head on mean-pooled window outputs | Random Forest, grid search | MLP 256→128, GELU, dropout 0.1, AdamW |
| Model selection | early stopping on validation MCC (stratified 10% of train) | 4-fold CV on train (AUROC binary, accuracy multiclass) | early stopping on a 15% train holdout |
| Seeds | 1 | 1 | 3 (mean) |
| Test | MCC on the official test split, evaluated once | same | same |

**The protocols differ** (end-to-end training vs frozen features + probe): the comparison says how the method does on
these tasks, not that it is a better representation. The MLP on 6-mer frequencies is the closest baseline: a small
supervised network on composition features.

- Model: `MultiChannelKmerAttention`, 2 channels, k=4, windows 64 and 256, overlap 0.3, `de=128`, `dk=64`,
  channels averaged by `kmer_att_mean_pooling`, then `nn.Linear(128, n_classes)`.
- Training: AdamW (lr 1e-3, weight decay 0.01), batch 256, up to 100 epochs, patience 10, seed 42, single seed, no tuning.
- Data and labels: loaded with `src.data.loader.load_dataset` of
  [genome-cgr-embedding](https://github.com/vincenzocivale/genome-cgr-embedding) (sequences uppercased), so rows and
  labels match the paper's results.
- Baselines: `camera_ready/` of genome-cgr-embedding, not recomputed. `results_k6.csv` (RF: 6-mer, NTv3, HyenaDNA,
  DNABERT-2, Caduceus, Evo2) and `probe_standard_mlp_dataset.csv` (MLP: same representations). Camera-ready MCC are
  rounded to 3 decimals.

## Reproduce

```bash
python kmer_attention/bench_supervised.py \
  --cgr-root /path/to/genome-cgr-embedding \
  --data-root /path/to/genome-cgr-embedding/data/dna_foundation_benchmark \
  --out results/supervised_k4_w64-256_o0.3
```

One JSON per dataset (test metrics, per-epoch history, config); existing files are skipped, so the run resumes.
Since the runs below on the embedding MLP and the FFN, features come from [fast_features.py](fast_features.py) (batched
on the GPU, padded once): same features, batches and results as before (checked on 4 datasets: identical MCC and
per-epoch history), 2.5–4× faster per dataset.
At the end `summary.csv` joins the paper's MCC per dataset and `comparison.csv` gives mean ΔMCC, wins and paired
Wilcoxon against each baseline; with all JSONs present the script only rebuilds these two files. Run on hal (1x A100 40GB), env `cgr_bench`
(torch 2.8, transformers 5.3): ~2h10m for the 57 datasets. The k-mer windows are computed in the main process
(~1.7 ms per sequence); forked DataLoader workers deadlocked on that machine.

## Results

[`summary.csv`](../results/supervised_k4_w64-256_o0.3/summary.csv) (per dataset),
[`comparison.csv`](../results/supervised_k4_w64-256_o0.3/comparison.csv) (all baselines).
k-mer attention, supervised: mean test MCC **0.511** (n=57). Paired Wilcoxon signed-rank over the 57 datasets:

| vs | baseline mean MCC | mean ΔMCC | wins | p |
|---|---|---|---|---|
| RF 6-mer | 0.500 | +0.011 | 32/57 | 0.58 |
| MLP 6-mer | 0.529 | −0.018 | 17/57 | 1.5e-3 |
| RF NTv3 | 0.562 | −0.051 | 15/57 | 1.0e-4 |
| MLP NTv3 | 0.598 | −0.087 | 4/57 | 2.2e-10 |

Against the other FMs: above HyenaDNA, DNABERT-2 and Evo2 with both probes, above Caduceus RF (p=0.09), below
Caduceus MLP (12/57, p=1e-3), level with HyenaDNA MLP.

- Largest gains over MLP 6-mer: `splice/splice_site_type_NT` (+0.25), `iDNA_ABF/5mC` (+0.15),
  `splice/splice_site_type_DNABERT` (+0.13), `mouse/mouse_TFBS_3` (+0.07).
- Largest losses: `genomic_benchmark/promoter_notata_251bps` (−0.15), `genomic_benchmark/enhancer_ensembl` (−0.12),
  `splice/donors` and `virus/covid_variants` (−0.11), `EMP/Yeast_H4ac` and `EMP/Yeast_H3K4me3` (−0.09).

## Reading

The method is level with the RF on 6-mers but below the MLP on the same 6-mer frequencies, and clearly below NTv3 with
either probe. The gains over the 6-mer RF on very short sequences (< 120 bp, n=23: 0.435 vs 0.399) disappear against
the 6-mer MLP (0.440): they came from the RF being weak on sparse 6-mer counts, not from the windows or the attention.
On those sequences the 256 window yields one window and the 64 window one or two, so attention over windows does
little there.

## Single channel with CLS pooling

Same protocol, one channel only and CLS pooling (`--wins 64 --pooling cls`, `--wins 256 --pooling cls`; 113,858
parameters for a binary task), run on 2026-11-27 on an RTX 3070 Laptop (30 and 23 min).
[`w64`](../results/supervised_k4_w64_o0.3_cls/summary.csv), [`w256`](../results/supervised_k4_w256_o0.3_cls/summary.csv).

| vs two channels, mean pooling (0.511) | mean MCC | mean ΔMCC | wins | p |
|---|---|---|---|---|
| window 64, CLS | 0.494 | −0.017 | 24/57 | 0.034 |
| window 256, CLS | 0.505 | −0.006 | 31/57 | 0.94 |

Mean test MCC by sequence length (CNN: [baseline_cnn](../baseline_cnn/README.md)):

| length | n | w256 CLS | two channels | RF 6-mer | MLP 6-mer | CNN | RF NTv3 | MLP NTv3 |
|---|---|---|---|---|---|---|---|---|
| < 120 bp | 23 | 0.438 | 0.435 | 0.399 | 0.440 | 0.590 | 0.430 | 0.486 |
| 120–400 bp | 13 | 0.645 | 0.641 | 0.617 | 0.686 | 0.654 | 0.700 | 0.704 |
| ≥ 400 bp | 21 | 0.493 | 0.513 | 0.538 | 0.529 | 0.565 | 0.620 | 0.656 |
| all | 57 | 0.505 | 0.511 | 0.500 | 0.529 | 0.595 | 0.562 | 0.598 |

One 256 channel with CLS matches the two-channel model at half the parameters; window 256 beats window 64
(+0.011, p=0.007), mostly on sequences ≥ 400 bp. Below 400 bp the variants are identical: one or few windows, so
neither the second channel nor the pooling matter. On sequences ≥ 400 bp, where windows are many, k-mer attention is
below every baseline, the 6-mer RF included.

## Single channel with CLS and RoPE

Same as above plus `--rope` (RoPE over window positions, no extra parameters), run on 2026-11-27 on an RTX 3070
Laptop (30 min each). [`w64`](../results/supervised_k4_w64_o0.3_cls_rope/summary.csv),
[`w256`](../results/supervised_k4_w256_o0.3_cls_rope/summary.csv).

| | mean MCC | vs CLS, same window | vs two channels (0.511) | vs MLP 6-mer (0.529) |
|---|---|---|---|---|
| window 64, CLS + RoPE | 0.514 | +0.020, 25/57, p=0.63 | +0.003, p=0.55 | −0.015, 19/57, p=0.004 |
| window 256, CLS + RoPE | 0.515 | +0.010, 29/57, p=0.17 | +0.004, p=0.18 | −0.014, 23/57, p=0.07 |

| length | n | w64 RoPE | w256 RoPE | w64 CLS | w256 CLS | two channels | MLP 6-mer | CNN | MLP NTv3 |
|---|---|---|---|---|---|---|---|---|---|
| < 120 bp | 23 | 0.429 | 0.435 | 0.432 | 0.438 | 0.435 | 0.440 | 0.590 | 0.486 |
| 120–400 bp | 13 | 0.638 | 0.646 | 0.640 | 0.645 | 0.641 | 0.686 | 0.654 | 0.704 |
| ≥ 400 bp | 21 | 0.531 | 0.521 | 0.472 | 0.493 | 0.513 | 0.529 | 0.565 | 0.656 |

| splice | w64 RoPE | w256 RoPE | w64 CLS | w256 CLS | MLP 6-mer | CNN | MLP NTv3 |
|---|---|---|---|---|---|---|---|
| acceptors | 0.510 | 0.549 | 0.337 | 0.459 | 0.469 | 0.607 | 0.799 |
| donors | 0.484 | 0.547 | 0.294 | 0.302 | 0.485 | 0.605 | 0.800 |
| splice_site_type_DNABERT | 0.563 | 0.273 | 0.164 | 0.244 | 0.254 | 0.348 | 0.634 |
| splice_site_type_NT | 0.578 | 0.343 | 0.212 | 0.310 | 0.207 | 0.276 | 0.618 |

RoPE changes nothing below 400 bp (one or few windows) and lifts sequences ≥ 400 bp to the 6-mer MLP level
(window 64: 0.472 → 0.531). The gain is mostly splice: on `splice_site_type_*` window 64 with RoPE goes from about
0.2 to 0.56–0.58, well above the CNN (0.28–0.35) and close to NTv3 (0.62–0.63); window 256 yields only one or two
windows on these 400 bp sequences and gains little. Positional resolution matters: below 120 bp every variant has a
single window, so position is absent and the gap to the CNN (0.43 vs 0.59) stays.

## Non-linearity on the frequencies (window 256, CLS + RoPE)

One change each on top of window 256 + CLS + RoPE (0.515), run on 2026-11-27 on an RTX 3070 Laptop.

| variant | flag | params | mean MCC | vs base | < 120 bp | 120–400 bp | ≥ 400 bp | MCC = 0 |
|---|---|---|---|---|---|---|---|---|
| base | | 113,858 | 0.515 | | 0.435 | 0.646 | 0.521 | — |
| CLR frequencies | `--freq-transform clr` | 113,858 | 0.501 | −0.014, 14/57, p=2e-4 | 0.427 | 0.641 | 0.494 | — |
| embedding MLP | `--embed-mlp` | 130,626 | 0.518 | +0.003, 39/57, p=3e-4 | 0.446 | 0.666 | 0.504 | 2 |
| FFN after attention | `--ffn-mult 2` | 180,034 | 0.500 | −0.015, 32/57, p=0.33 | 0.434 | 0.607 | 0.505 | 3 |

- CLR (eps = 1/625) is worse everywhere.
- The embedding MLP wins on 2 datasets out of 3, mostly short and mid-length sequences, and is level with the 6-mer
  MLP (p=0.49).
- Both the embedding MLP and the FFN collapse on some datasets: training loss stuck at ln 2 from the first epoch,
  constant predictions, test MCC 0 (embedding MLP: `splice/donors`, `EMP/Yeast_H3K4me3`; FFN: `splice/donors`,
  `iDHS-EL/DNase_I`, `deep4mc/E.coli_4mC`). The base never collapsed. These zeros pull the means down; without them
  the FFN is level with the base. Likely cause: the input scale (frequencies ~1/625, so `W·f` is ~5% of the bias); on 4
  of these datasets scaling the frequencies by 625 (`--freq-transform scale`) removed the collapse, not yet run on the
  57 datasets.

## Preprocessing aligned with the paper (no N, StandardScaler)

As in genome-cgr-embedding: N bases dropped and k-mers over A, C, G, T (`--no-n`, 256 4-mers instead of 625), and a
per-k-mer StandardScaler fitted on the training windows (`--freq-transform standard`), as the paper's MLP and linear
probes do. Window 256 + CLS + RoPE, run on 2026-11-27 on an RTX 3070 Laptop (6–8 min each). No collapse in any run.

| variant | params | mean MCC | vs base std | < 120 bp | 120–400 bp | ≥ 400 bp |
|---|---|---|---|---|---|---|
| base | 66,626 | 0.511 | | 0.423 | 0.654 | 0.520 |
| + embedding MLP | 83,394 | 0.524 | +0.012, 42/57, p=8e-4 | 0.430 | 0.668 | 0.537 |
| + FFN (`--ffn-mult 2`) | 132,802 | 0.521 | +0.009, 37/57, p=0.011 | 0.426 | 0.660 | 0.538 |
| + embedding MLP + FFN | 149,570 | 0.526 | +0.015, 43/57, p=4e-4 | 0.427 | 0.675 | 0.543 |
| MLP 6-mer (paper) | | 0.529 | | 0.440 | 0.686 | 0.529 |
| CNN | 174,082 | 0.595 | | 0.590 | 0.654 | 0.565 |

- The collapse of the deeper variants was the input scale: with standardized inputs both train on every dataset.
- On the base, which never collapsed, the aligned preprocessing is not better than raw frequencies (0.511 vs 0.515,
  14/57, p=0.004).
- Embedding MLP and FFN help by the same amount (FFN vs embedding MLP: −0.003, 19/57, p=0.07), and their
  per-dataset gains over the base are strongly correlated (r = 0.77).
- Both together add little over the embedding MLP alone (+0.002, 31/57, p=0.74) for 66k more parameters.
- The embedding MLP is level with the 6-mer MLP (p=0.23) with 4-mers and 83k parameters, and above it on sequences
  ≥ 400 bp. Below 120 bp (one window) the gap to the CNN (0.43 vs 0.59) stays.

## Two channels, concatenated (fine window + 256)

A second channel with a small window and k=3 next to window 256 / k=4, each with CLS + RoPE + embedding MLP, aligned
preprocessing; the two CLS outputs are concatenated before the linear head (`--wins 256 W --k 4 3 --overlap 0.3 0.5
--fusion concat`). 142,210 parameters for a binary task (82% of the CNN). Run on 2026-11-28 on an RTX 3070 Laptop
(18 and 17 min).

| vs | baseline mean MCC | 256 + 32: 0.554 | 256 + 16: 0.589 |
|---|---|---|---|
| single channel w256 (embedding MLP) | 0.524 | +0.030, 33/57, p=0.007 | +0.065, 43/57, p=9e-7 |
| MLP 6-mer | 0.529 | +0.025, 28/57, p=0.77 | +0.060, 33/57, p=0.012 |
| RF NTv3 | 0.562 | −0.008, 21/57, p=0.13 | +0.028, 27/57, p=0.61 |
| CNN | 0.595 | −0.041, 18/57, p=0.010 | −0.006, 21/57, p=0.064 |
| MLP NTv3 | 0.598 | −0.044, 12/57, p=2e-5 | −0.009, 21/57, p=0.23 |

| length | n | 256 + 16 | 256 + 32 | MLP 6-mer | CNN | MLP NTv3 |
|---|---|---|---|---|---|---|
| < 60 bp | 10 | 0.436 | 0.294 | 0.295 | 0.544 | 0.341 |
| 60–120 bp | 13 | 0.555 | 0.543 | 0.552 | 0.625 | 0.598 |
| 120–400 bp | 13 | 0.700 | 0.698 | 0.686 | 0.654 | 0.704 |
| ≥ 400 bp | 21 | 0.615 | 0.596 | 0.529 | 0.565 | 0.656 |

- With the 16 bp window (step 8: 4 windows on 41 bp) the model is level with the CNN and frozen NTv3 + MLP over the
  57 datasets. Window 32 gives a single window on 41 bp sequences, hence no change below 60 bp.
- `splice`: 0.801 (CNN 0.459, NTv3 MLP 0.713); `iDNA_ABF`: 0.691 (CNN 0.657); `deep4mc`: 0.333 (window 32: 0.168,
  CNN 0.507).
- Left gap: below 120 bp the CNN is still ~0.1 higher (1/10 and 1/13 wins); above 120 bp the model wins 19/34.
- Caveats: one seed; window, k, overlap and the other choices on this page were made looking at test MCC, so these
  numbers need a clean protocol (selection on validation) and more seeds before any claim.

Open points:
- Clean model-selection protocol and 3–5 seeds (CNN included); stronger baselines (position-aware CNN, fine-tuned FM).
- Sequences below 120 bp (window 8, positions inside the window).
- No positional encoding across windows: with mean pooling the representation ignores window order.
- Multi-scale: concatenate channels with different windows or k instead of averaging them.
- Next check: the same supervised training without attention (windowed k-mer frequencies → MLP → same head) and a small
  one-hot CNN, to isolate what windows and attention add.

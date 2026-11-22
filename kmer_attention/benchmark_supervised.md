# Supervised k-mer attention on the k-mer DNA benchmark

Comparison of k-mer attention with 6-mer frequencies and NTv3 on the 57 classification datasets used in
"What DNA Foundation Models Learn Beyond Sequence Composition" (DNA Foundation Models Benchmark, Feng et al. 2025,
official train/test splits). Run on 2026-11-22.

## Protocol

| | k-mer attention (this run) | 6-mer, NTv3-650M-pre (paper results) |
|---|---|---|
| Training | end-to-end, supervised, one model per dataset | frozen features (6-mer frequencies; NTv3 last layer, mean pooled) |
| Classifier | linear head on mean-pooled window outputs | Random Forest, grid search, 4-fold CV on train |
| Model selection | early stopping on validation MCC (stratified 10% of train) | CV score (AUROC binary, accuracy multiclass) |
| Test | MCC on the official test split, evaluated once | same |

**The protocols differ** (end-to-end training vs frozen features + RF): the comparison says how the method does on
these tasks, not that it is a better representation.

- Model: `MultiChannelKmerAttention`, 2 channels, k=4, windows 64 and 256, overlap 0.3, `de=128`, `dk=64`,
  channels averaged by `kmer_att_mean_pooling`, then `nn.Linear(128, n_classes)`.
- Training: AdamW (lr 1e-3, weight decay 0.01), batch 256, up to 100 epochs, patience 10, seed 42, single seed, no tuning.
- Data and labels: loaded with `src.data.loader.load_dataset` of
  [genome-cgr-embedding](https://github.com/vincenzocivale/genome-cgr-embedding) (sequences uppercased), so rows and
  labels match the paper's results.
- Baselines: `results/classification/records_rf.csv` of genome-cgr-embedding (`kmer_k6_MCC`,
  `fm_NTv3_650M_pre_MCC`), not recomputed.

## Reproduce

```bash
python kmer_attention/bench_supervised.py \
  --cgr-root /path/to/genome-cgr-embedding \
  --data-root /path/to/genome-cgr-embedding/data/dna_foundation_benchmark \
  --out results/supervised_k4_w64-256_o0.3
```

One JSON per dataset (test metrics, per-epoch history, config); existing files are skipped, so the run resumes.
At the end `summary.csv` joins the paper's 6-mer and NTv3 MCC. Run on hal (1x A100 40GB), env `cgr_bench`
(torch 2.8, transformers 5.3): ~2h10m for the 57 datasets. The k-mer windows are computed in the main process
(~1.7 ms per sequence); forked DataLoader workers deadlocked on that machine.

## Results

[`results/supervised_k4_w64-256_o0.3/summary.csv`](../results/supervised_k4_w64-256_o0.3/summary.csv)

| Mean test MCC (n=57) | |
|---|---|
| k-mer attention, supervised | **0.511** |
| 6-mer RF | 0.500 |
| NTv3-650M-pre RF | 0.562 |

Paired Wilcoxon signed-rank over the 57 datasets:

| vs | mean ΔMCC | wins | p |
|---|---|---|---|
| 6-mer RF | +0.011 | 32/57 | 0.57 |
| NTv3 RF | −0.051 | 15/57 | 1.1e-4 |

- Largest gains over 6-mer: `prom/promoter_*_70bps` (+0.21, +0.24), `splice/splice_site_type_*` (+0.21, +0.25),
  `prom/promoter_*_300bps` (+0.16, +0.15), `iDNA_ABF/5mC` (+0.18), the `deep4mc` 4mC sets.
- Largest losses: `genomic_benchmark/regulatory_region_type` (−0.24), `splice/donors` and `acceptors` (−0.18, −0.11),
  `mouse/mouse_TFBS_4` (−0.17), `EMP/Yeast_H3K4me3` (−0.17), `EMP/Yeast_H4ac` (−0.13).

## Reading

On average the method matches 6-mer frequencies and stays clearly below NTv3. The gains concentrate where the RF on
6-mers is weak: very short sequences (41–101 bp) and multiclass splice tasks. On sequences of 41–101 bp the 256 window
yields one window and the 64 window one or two, so attention over windows does little there. The gains likely come from
supervised end-to-end training rather than from attention.

Open points:
- No positional encoding across windows: with mean pooling the representation ignores window order.
- Next check: the same supervised training without attention (k-mer frequencies → MLP → same head) to isolate what
  attention adds.

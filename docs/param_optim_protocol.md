# Parameter-optimization protocol

Rules for every run that compares models or configurations of the SLKT front-end (and of the models it is compared with)
on the 57 classification datasets. Metric: **MCC**.

Scope: the development set is the 57 benchmark datasets plus one long-sequence task, GUE+ virus species classification
(5,000 bp, 25 classes; `GUE_plus/virus_species_40`), included so that the coarse channel and the fusion of the scales
are optimized on sequences with many windows. Every choice, the front-end parameters included (k, window, overlap of each
channel), is made on validation under the rules below; the claims rest on data never used for any choice (GUE+ fungi
species classification at 10,000 bp is held out for this).

## 1. One fixed split for every run

- The official test split of each dataset is not used during development.
- The 57 benchmark datasets: the official train split is divided once into **fit** (90%) and **validation** (10%),
  stratified by label, seed 42.
- GUE+ virus: the official **dev** split (500 rows, 20 per class) is the validation set and the whole official train
  split (4,000 rows) is used for training. A 10% split of train would leave 16 rows per class; GUE+ ships a dev split,
  and using it is the standard protocol for that benchmark.
- The split is the same for every model, configuration and seed. A difference between two runs must come from the
  model, not from different examples.

## 2. The split is saved, with hashes

- Validation row indices: `src/kmerbench/dataset/val_idx.npz`, one array per dataset (0-based rows of `train.csv`,
  header excluded; for GUE+ virus, rows of `train.csv` followed by `dev.csv`, so the validation rows are the dev rows).
- Manifest: [`src/kmerbench/dataset/splits.json`](../src/kmerbench/dataset/splits.json): for each dataset the sizes, the
  number of classes, the SHA-256 of every source CSV (`train.csv`, plus `dev.csv` for GUE+) and of the validation
  indices, plus the SHA-256 of the `.npz`.
- `kmerbench.dataset.data.load_split` checks the hashes and refuses to run if the data or the indices changed.
- `python -m kmerbench splits` only adds datasets missing from the manifest; frozen entries are never rewritten (the
  GUE+ task was added this way, the 57 entries are unchanged).

## 3. Seeds

- **3 seeds: 42, 43, 44.** A seed changes only the model: initialization and batch order. The split never changes.
- Per dataset: mean ± standard deviation of validation MCC across the 3 seeds. Overall: mean of the per-dataset means.
- Every run records the seed, the full configuration and the hash of the split in its JSON.

## 4. Validation for every decision, test once

- Early stopping, hyperparameters, choice between variants and "does this idea work?" all use validation MCC.
- The test split, and later the external cohort, is evaluated **once**, at the end, with the configurations frozen.
  If a test result leads to a change, that test is spent.
- The validation MCC that is reported is the one of the epoch chosen by early stopping on the same validation set.
  It is optimistic as an estimate of performance, by the same amount for every method. Use it to rank methods, not
  to report how good a method is.

## 5. Same optimization budget for every method

- Before running, each method gets a search space and a number of trials, written down here.
- Every method gets the same number of trials (or the same compute), with a search space of comparable size.
  Otherwise the method that received more tuning wins by construction.

## 6. One global configuration per method

- Each method gets **one** configuration, the same on all 58 development datasets.
- It is chosen by the **mean validation MCC across the 58 datasets** (mean over the 3 seeds). The GUE+ virus task
  weighs 1/58 of that mean, so its validation MCC is reported separately, next to the mean.
- Allowed per dataset: what the dataset imposes (number of classes, number of windows) and the epoch selected by early
  stopping.
- Why: it matches the claim of one front-end for all tasks. It avoids picking, dataset by dataset, the configuration that is
  luckiest on a small validation set. It can be applied unchanged to the external cohort.

## Precision

All runs use **bf16 mixed precision** (`torch.autocast`, CUDA), for every method, in optimization, benchmark and final
evaluation alike, so precision is not a variable of the comparison. Weights and optimizer stay fp32; softmax,
LayerNorm and the loss run in fp32; k-mer counting, the StandardScaler and the metrics are outside autocast.
`--no-bf16` gives fp32 (output folder suffix `_fp32`). Each result JSON records the precision used.

## Training and early stopping

- AdamW, lr 1e-3, weight decay 0.01, at most 100 epochs, for every method.
- Early stopping on validation MCC with patience 10, but **never before 30 epochs** (`--min-epochs 30`). Transformers
  can sit on an initial plateau (loss ln 2, validation MCC 0) for about 20 epochs before they start learning: with
  patience 10 alone the CNN + RoPE baseline stopped at epoch 10 with MCC 0 on `iDNA_ABF/5mC`, and reached 0.905 when
  allowed to continue. The rule applies to every method.
- The best epoch (highest validation MCC) is restored.

## Batch size

- **256 rows per optimizer step** for every method and every dataset.
- When a model does not fit in memory (long sequences, CNN stems), `--micro-bs` splits each batch into smaller forward
  passes and accumulates the gradients: the optimizer still sees batches of 256. It changes memory, not training
  (checked: same validation MCC on `iDNA_ABF/5mC` with micro-batches of 64 and 256).
- Consequence for the models: no BatchNorm (its statistics would depend on the micro-batch); use LayerNorm or
  GroupNorm, CNN baselines included.

## Small validation sets

Some validation sets are small, and their MCC is noisy (it can move by about ±0.1 between seeds or configurations). The
noise is declared, not corrected. Smallest (validation rows): `iDHS-EL/DNase_I` 72, `iPro-WAEL/Promoter_B_amyloliquefaciens`
149, `mouse/mouse_TFBS_4` 167, `mouse/mouse_TFBS_3` 230, `iPro-WAEL/Promoter_Arabidopsis_TATA` 307, `iDNA_ABF/5mC` 329; GUE+ virus has 500 rows but 25 classes (20 per class).

## Run

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m kmerbench val --config configs/slkt_transformer.yaml --dry-run   # resolved config and output folder
python -m kmerbench val --config configs/slkt_transformer.yaml             # 58 datasets × 3 seeds
python -m kmerbench queue configs/window_search/*.yaml                    # several runs in a row, then aggregate
python -m kmerbench aggregate                                              # one table over all runs
```

Each run writes `results/val_<model>_k<k>_w<wins>_o<overlap>_de<de><encoder options>/`: one JSON per dataset and seed
(resumable), `val_summary.csv` (validation MCC per seed, mean and std per dataset, median length, length band) and
`val_table.csv`. MCC is always reported **overall and by length band** (median length of the training sequences:
< 60, 60-400, 400-2000, >= 2000 bp). `aggregate` collects every run into `results/aggregate.csv` and `results/aggregate.md`.
The test split is never loaded.

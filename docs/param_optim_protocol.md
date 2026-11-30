# Parameter-optimization protocol

Rules for every run that compares models or configurations of the SLKT front-end (and of the models it is compared with)
on the 57 classification datasets. Metric: **MCC**.

Scope: the 57 datasets are the development set. Every choice, the front-end parameters included (k, window, overlap of
each channel), is made on validation under the rules below; the claims rest on an independent external cohort.

## 1. One fixed split for every run

- The official test split of each dataset is not used during development.
- The official train split is divided once into **fit** (90%) and **validation** (10%), stratified by label, seed 42.
- The split is the same for every model, configuration and seed. A difference between two runs must come from the
  model, not from different examples.

## 2. The split is saved, with hashes

- Validation row indices: `src/kmerbench/dataset/val_idx.npz`, one array per dataset (0-based rows of `train.csv`,
  header excluded).
- Manifest: [`src/kmerbench/dataset/splits.json`](../src/kmerbench/dataset/splits.json): for each dataset the sizes, the
  number of classes, the SHA-256 of `train.csv` and of the validation indices, plus the SHA-256 of the `.npz`.
- `kmerbench.dataset.data.load_split` checks both hashes and refuses to run if the data or the indices changed.
- Built once with `python -m kmerbench splits`. The command refuses to overwrite an existing split.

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

- Each method gets **one** configuration, the same on all 57 datasets.
- It is chosen by the **mean validation MCC across the 57 datasets** (mean over the 3 seeds).
- Allowed per dataset: what the dataset imposes (number of classes, number of windows) and the epoch selected by early
  stopping.
- Why: it matches the claim of one front-end for all tasks. It avoids picking, dataset by dataset, the configuration that is
  luckiest on a small validation set. It can be applied unchanged to the external cohort.

## Precision

All runs use **bf16 mixed precision** (`torch.autocast`, CUDA), for every method, in optimization, benchmark and final
evaluation alike, so precision is not a variable of the comparison. Weights and optimizer stay fp32; softmax,
LayerNorm and the loss run in fp32; k-mer counting, the StandardScaler and the metrics are outside autocast.
`--no-bf16` gives fp32 (output folder suffix `_fp32`). Each result JSON records the precision used.

## Small validation sets

Some validation sets are small, and their MCC is noisy (it can move by about ±0.1 between seeds or configurations). The
noise is declared, not corrected. Smallest (validation rows): `iDHS-EL/DNase_I` 72, `iPro-WAEL/Promoter_B_amyloliquefaciens`
149, `mouse/mouse_TFBS_4` 167, `mouse/mouse_TFBS_3` 230, `iPro-WAEL/Promoter_Arabidopsis_TATA` 307, `iDNA_ABF/5mC` 329.

## Run

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m kmerbench val --config configs/slkt_flat.yaml --dry-run      # resolved config and output folder
python -m kmerbench val --config configs/slkt_flat.yaml                # 57 datasets × 3 seeds
```

Output in `results/val_<model>_k<k>_w<wins>_o<overlap>_de<de>/`: one JSON per dataset and seed (resumable) and
`val_summary.csv` (validation MCC per seed, mean and std per dataset). The test split is never loaded.

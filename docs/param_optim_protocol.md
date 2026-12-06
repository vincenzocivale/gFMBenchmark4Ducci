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

- Validation row indices: `data/splits/val_idx.npz`, one array per dataset (0-based rows of `train.csv`,
  header excluded; for GUE+ virus, rows of `train.csv` followed by `dev.csv`, so the validation rows are the dev rows).
- Manifest: [`data/splits/splits.json`](../data/splits/splits.json): for each dataset the sizes, the
  number of classes, the SHA-256 of every source CSV (`train.csv`, plus `dev.csv` for GUE+) and of the validation
  indices, plus the SHA-256 of the `.npz`.
- `training_scripts.data.load_split` checks the hashes and refuses to run if the data or the indices changed.
- `python -m training_scripts splits` only adds datasets missing from the manifest; frozen entries are never rewritten (the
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

### Search spaces

Common to all: the encoder (2-layer transformer, de 128, 4 heads, ffn ×4, RoPE in bp), training (below), 58 datasets ×
3 seeds. Each search runs in rounds; a round starts only when the previous one is complete, and every choice uses the
results of the current protocol (not `results/old_protocol/`).

**SLKT, 13 configurations** (`configs/window_search/`), forward selection over window sets:
- round 1, 10 configurations:
  - single scales: w16 (k3), w64 (k3), w256 (k4);
  - every pair and the triple: 16+64, 16+256, 64+256, 16+64+256;
  - the global channel (one window over the whole sequence, k6) added to the two best window sets of the first
    window search, which were within seed noise of each other (16+256 and 16+64+256);
  - the global channel alone: a control, equivalent to a classifier on whole-sequence k-mer frequencies (the prior
    k-mer frequency approach), run in the same encoder and protocol.
- round 2, 3 configurations: channel fusion mechanisms, on the window set chosen after round 1.

**CNN + RoPE baseline, 10 configurations** (`configs/cnn_search/`):
- round 1, 6 configurations: stem block {simple: conv–LayerNorm–GELU + max pool, constant width; NTv3: pre-LN conv +
  residual pointwise conv, average pool, channels growing from width/4 to width} × downsampling {×8, ×32, ×128}
  (3, 5, 7 pooling stages); first kernel 15; 1000-step lr warmup (see "Learning-rate warmup").
- round 2, 4 configurations, on the round-1 configuration with the highest mean validation MCC over the 58 datasets
  (no tie rule: for a baseline, the strongest configuration): first kernel 9 and 21; 2 conv blocks per stage; stem
  width 256 projected to de 128.

The CNN is chosen automatically by that rule, as the strongest baseline. The SLKT window set is a design choice of the
proposed method and also weighs results by length band and efficiency; the criterion is reported with the results.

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

- AdamW, constant lr 1e-3, weight decay 0.01, for every method; the CNN + RoPE baseline adds a 1000-step linear
  warmup (see "Learning-rate warmup" below).
- Early stopping on validation MCC with patience 10, but **never before 30 epochs and 3000 optimizer steps**
  (`--min-epochs 30 --min-steps 3000`): minimum epochs = max(30, ⌈3000 / steps per epoch⌉). At most 100 epochs, raised
  to minimum + patience when the minimum is larger. The rules apply to every method and every dataset.
- Why a minimum at all: transformers can sit on an initial plateau (loss ln 2, validation MCC 0) before they start
  learning. With patience 10 alone the CNN + RoPE baseline stopped at epoch 10 with MCC 0 on `iDNA_ABF/5mC`, and
  reached 0.905 when allowed to continue.
- Why in steps as well: the plateau ends after a number of optimizer steps, not epochs, and a small dataset has few
  steps per epoch (`iDHS-EL/DNase_I`, 639 training rows = 3 steps per epoch = 90 steps in 30 epochs). With 30 epochs
  only, the CNN + RoPE baseline stayed at MCC ≈ 0 on `iDHS-EL/DNase_I` and `mouse/mouse_TFBS_1`, `_4`, `_5`; with
  3000 steps it left the plateau in 11 of 12 runs (validation MCC 0.000 / 0.064 / 0.064 / 0.134 → 0.400 / 0.317 /
  0.504 / 0.390; one `mouse_TFBS_4` seed stays at 0.08). Check runs: `results/protocol_checks/min_steps_cnn_small_datasets`.
  The rule changes training on every dataset with fewer than 25,600 training rows (42 of 58).
- The best epoch (highest validation MCC) is restored, so a longer minimum cannot lower the validation MCC of a run.
- Each result JSON records the effective budget (`min_epochs_eff`, `max_epochs_eff`).

### Learning-rate warmup

- **CNN + RoPE: linear warmup over the first 1000 optimizer steps**, then constant lr 1e-3 (`warmup_steps: 1000` in
  `configs/cnn_search/`). **SLKT: no warmup.** The step counter runs over the whole training, so on a small dataset
  the warmup spans several epochs (inside the 3000-step minimum).
- Why the CNN needs it: without warmup, many CNN runs of round 1 never left the initial plateau (loss ln 2, validation
  MCC ≈ 0) within the whole budget: runs with validation MCC < 0.05, out of 174 per configuration, 68 (simple ×32),
  36 (NTv3 ×32), 130 (simple ×128), 99 (NTv3 ×128), and isolated runs at ×8 (simple ×8, `EMP/Yeast_H3K4me1` seed 42:
  0.000, the other seeds 0.33). It is an optimization failure, not a loss of information by downsampling: with warmup
  the same configurations learn on every seed and come close to ×8. Those runs are kept in
  `results/protocol_checks/cnn_round1_no_warmup` and are not used for any choice.
- Why per method: warmup was tested on both front-ends, on 4 pilot datasets (`tf/Human_TFBS_1`, `EMP/Yeast_H3K4me1`,
  `deep4mc/C.elegans_4mC`, `iDHS-EL/DNase_I`) × 3 seeds, with 0, 200 and 1000 steps. Mean validation MCC over the 4:

  | | no warmup | 200 steps | 1000 steps |
  |---|---|---|---|
  | CNN simple ×128 | 9 of 9 runs at MCC ≈ 0 (first 3 datasets) | 4 of 12 runs at MCC ≈ 0 | all runs learn (first 3 datasets: 0.540 / 0.355 / 0.767) |
  | CNN NTv3 ×32 | 5 of 9 runs at MCC ≈ 0 (first 3 datasets) | all runs learn | all runs learn |
  | CNN simple ×8 | 1 run at 0.000 | – | all runs learn, 0.561 (DNase_I 0.407 → 0.593) |
  | SLKT 16+256+global | 0.529 | 0.525 | 0.508 (−0.02 on each of the 4 datasets) |

  200 steps do not unblock every CNN stem; 1000 steps do, and cost SLKT 0.02 on every pilot dataset (SLKT reaches its
  best validation MCC within the first 1–2 epochs, when the warmup keeps the lr low). Each front-end therefore uses the
  setting under which it trains best; a lower constant lr (3e-4, no warmup) was also tried on the CNN and left one run
  of 9 at MCC 0.11. Pilot runs and logs: `results/protocol_checks/warmup_pilot`.
- Models combining both front-ends (CNN + SLKT) get the same pilot test (0 / 200 / 1000 steps) before their search.

Superseded protocol: the first window search (SLKT window sets, the global channel and the first CNN + RoPE run) used
30 epochs as the only minimum. Those results are kept in `results/old_protocol/` for reference and are not used for any
choice; every configuration is rerun with the rule above, and all choices are made on the rerun results.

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
python -m training_scripts val --config configs/slkt_transformer.yaml --dry-run   # resolved config and output folder
python -m training_scripts val --config configs/slkt_transformer.yaml             # 58 datasets × 3 seeds
python -m training_scripts queue configs/window_search/*.yaml                    # several runs in a row, then aggregate
python -m training_scripts aggregate                                              # one table over all runs
```

Each run writes `results/val_<model>_k<k>_w<wins>_o<overlap>_de<de><encoder options>/`: one JSON per dataset and seed
(resumable), `val_summary.csv` (validation MCC per seed, mean and std per dataset, median length, length band) and
`val_table.csv`. MCC is always reported **overall and by length band** (median length of the training sequences:
< 60, 60-400, 400-2000, >= 2000 bp). `aggregate` collects every run into `results/aggregate.csv` and `results/aggregate.md`.
The test split is never loaded.

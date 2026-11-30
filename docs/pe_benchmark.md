# Positional-encoding benchmark (R4) inside k-mer attention

Literature PEs inside the reference k-mer attention (2 channels w256 k4 + w16 k3, overlap 0.3/0.5, CLS pooling,
embedding MLP, concat fusion, `--no-n`, standardized frequencies). Only the PE changes. 57 classification datasets of the
k-mer-dna benchmark (official splits), 90/10 stratified split of train for early stopping on val MCC, seed 42, test MCC.
One seed: all numbers are provisional. Run on hal (A100), code at `85d75f7`, results in `results/pe/<name>/`.

Run one PE: `PYTHONPATH=src python -m kmerbench run --config configs/reference.yaml --pe <name> [--pe-arg cls_bias=true] --out results/pe/<name>`
(see README for the list of PEs and how to add one). Table: `scripts/compare_runs.py --ref results/pe/rope results/pe/* ...`
(full per-dataset CSV: `results/pe/comparison_vs_rope.csv`).

| PE | mean MCC | < 60 bp (10) | 60–400 bp (26) | ≥ 400 bp (21) | wins vs RoPE | Wilcoxon p |
|---|---|---|---|---|---|---|
| RoPE (reference, rerun on hal; laptop run 0.589) | 0.590 | 0.436 | 0.629 | 0.614 | – | – |
| sinusoidal | 0.593 | 0.426 | 0.633 | 0.624 | 31/57 | 0.11 |
| learned | 0.588 | 0.424 | 0.626 | 0.620 | 27/57 | 0.51 |
| helix (sin/cos 2π·bp/10 on window centres) | 0.569 | 0.442 | 0.612 | 0.576 | 20/57 | 0.022 |
| helix_random (period 12.146 bp, control) | 0.569 | 0.437 | 0.616 | 0.573 | 19/57 | 0.004 |
| cpe (depthwise conv k=3 over windows) | 0.567 | 0.446 | 0.616 | 0.562 | 27/57 | 0.15 |
| t5 (cls_bias) | 0.552 | 0.378 | 0.619 | 0.552 | 10/57 | < 1e-3 |
| enformer basis, bp (cls_bias) | 0.551 | 0.368 | 0.620 | 0.551 | 15/57 | < 1e-3 |
| fire (cls_bias) | 0.544 | 0.354 | 0.618 | 0.542 | 12/57 | < 1e-3 |
| alibi (cls_bias, single-head slope 1/256) | 0.539 | 0.345 | 0.615 | 0.538 | 11/57 | < 1e-3 |
| none (NoPE) | 0.538 | 0.345 | 0.615 | 0.536 | 12/57 | < 1e-3 |
| *no attention, same windows flattened (R2)* | *0.597* | *0.486* | *0.622* | *0.618* | *27/57* | *0.82* |

Notes
- With one attention layer and CLS readout, a relative bias with zero CLS bias is exactly NoPE, so bias PEs were run with
  `cls_bias=true` (CLS = token at position 0). Only the CLS row of each bias is therefore tested.
- ALiBi at the default single-head slope behaves as NoPE; set `--pe-arg slope=...` if it is ever needed as a real baseline.
- The PE differences come from the 14 datasets where position matters (splice, 4mC/5mC/6mA, regulatory_region_type, mouse_TFBS_3):
  RoPE 0.574, absolute PEs 0.578–0.581, helix/cpe 0.50–0.52, bias PEs 0.40–0.45, NoPE 0.402, flattened windows without attention 0.635.
  No PE beats the no-attention baseline there (at most 2/14 datasets).
- helix at 10 bp = helix at a random period (p = 0.92): one frequency on 8 bp window centres carries no helical signal.

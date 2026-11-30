> Note (2026-11-29): the code moved into the `kmerbench` package (`src/kmerbench/`); paths and commands below name the old scripts, see README.md for the new ones.

# NTv3-650M-pre + LoRA on the 57 benchmark datasets

`bench_lora.py` fine-tunes `InstaDeepAI/NTv3_650M_pre` with hand-written LoRA (no peft) under the protocol of
`kmer_attention/bench_supervised.py`: 90/10 stratified split, seed 42, early stopping on val MCC, best state restored, test once.
Base frozen; LoRA (r=8, alpha=16, B=0 init) on `query_head.linear` and `value_head.linear` of the 12 self-attention blocks
(NTv3 has no fused qkv) + `nn.Linear(hidden, n_classes)` on the masked-mean pooled `hidden_states[-1]` (as `FMEmbedder`), after a fixed per-feature standardizer fitted on the training split at init (the raw features have outlier dimensions ~1000; LayerNorm does not fix this, it was tried).
AdamW lr 1e-4 (LoRA) / 1e-3 (head), wd 0.01, bs 32, bf16, epochs = max(10, ceil(1500 / steps per epoch)), patience 2 evaluations that cannot trigger before 300 optimizer steps.
Output: `results/ntv3_lora_r8/<dataset>.json` (resumable) and `summary.csv` (LoRA vs collaborator vs frozen NTv3 MLP/RF).

    /data2/home/vcivale/miniconda3/envs/cgr_bench/bin/python ntv3_lora/bench_lora.py --datasets iDHS-EL/DNase_I iDNA_ABF/5mC

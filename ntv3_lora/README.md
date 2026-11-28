# NTv3-650M-pre + LoRA on the 57 benchmark datasets

`bench_lora.py` fine-tunes `InstaDeepAI/NTv3_650M_pre` with hand-written LoRA (no peft) under the protocol of
`kmer_attention/bench_supervised.py`: 90/10 stratified split, seed 42, early stopping on val MCC, best state restored, test once.
Base frozen; LoRA (r=8, alpha=16, B=0 init) on `query_head.linear` and `value_head.linear` of the 12 self-attention blocks
(NTv3 has no fused qkv) + trainable fp32 `nn.LayerNorm(hidden)` + `nn.Linear(hidden, n_classes)` on the masked-mean pooled `hidden_states[-1]` (as `FMEmbedder`); the LayerNorm tames the outlier dimensions (values ~1000) of the pooled vector. Both count in `n_params`.
AdamW lr 1e-4 (LoRA) / 1e-3 (head), wd 0.01, bs 32, bf16, <=10 epochs, patience 2.
Output: `results/ntv3_lora_r8/<dataset>.json` (resumable) and `summary.csv` (LoRA vs collaborator vs frozen NTv3 MLP/RF).

    /data2/home/vcivale/miniconda3/envs/cgr_bench/bin/python ntv3_lora/bench_lora.py --datasets iDHS-EL/DNase_I iDNA_ABF/5mC

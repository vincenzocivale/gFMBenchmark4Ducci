# Validation MCC over all runs

Mean over datasets of the mean validation MCC across seeds; `seed_std` = mean per-dataset std across seeds; length bands by median training sequence length. Incomplete runs (fewer than 58 datasets) are marked `complete = False` and are not comparable.

| run | model | front_end | encoder | precision | n_datasets | complete | seeds | MCC_all | MCC <60 bp | MCC 60-400 bp | MCC 400-2000 bp | MCC >=2000 bp | seed_std | MCC GUE_plus/virus_species_40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val_cnn_de128_conv15_pool8_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x8 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6345 | 0.6653 | 0.6329 | 0.6386 | 0.2824 | 0.0158 | 0.2824 |
| val_transformer_k3-4-6_w16-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | transformer | k3-4-6 w16-256-0 o0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6308 | 0.4383 | 0.6755 | 0.6769 | 0.4253 | 0.0108 | 0.4253 |
| val_transformer_k3-4_w16-64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-3-4 w16-64-256 o0.5-0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6307 | 0.4897 | 0.6795 | 0.6467 | 0.4360 | 0.0101 | 0.4360 |
| val_transformer_k3-4_w16-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-4 w16-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6289 | 0.4930 | 0.6785 | 0.6408 | 0.4482 | 0.0096 | 0.4482 |
| val_transformer_k3_w16-64_o0.5_de128_L2_H4_ffn4_rope | transformer | k3-3 w16-64 o0.5-0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6183 | 0.4989 | 0.6582 | 0.6346 | 0.4343 | 0.0099 | 0.4343 |
| val_transformer_k3_w16_o0.5_de128_L2_H4_ffn4_rope | transformer | k3 w16 o0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6080 | 0.4952 | 0.6481 | 0.6211 | 0.4182 | 0.0101 | 0.4182 |
| val_transformer_k3-4_w64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-4 w64-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5884 | 0.3200 | 0.6688 | 0.6232 | 0.4531 | 0.0086 | 0.4531 |
| val_transformer_k4_w256_o0.3_de128_L2_H4_ffn4_rope | transformer | k4 w256 o0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5661 | 0.3170 | 0.6529 | 0.5820 | 0.4660 | 0.0080 | 0.4660 |
| val_transformer_k3_w64_o0.5_de128_L2_H4_ffn4_rope | transformer | k3 w64 o0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5644 | 0.2891 | 0.6350 | 0.6140 | 0.4386 | 0.0105 | 0.4386 |

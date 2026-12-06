# Validation MCC over all runs

Mean over datasets of the mean validation MCC across seeds; `seed_std` = mean per-dataset std across seeds; length bands by median training sequence length. Incomplete runs (fewer than 58 datasets) are marked `complete = False` and are not comparable.

| run | model | front_end | encoder | precision | n_datasets | complete | seeds | MCC_all | MCC <60 bp | MCC 60-400 bp | MCC 400-2000 bp | MCC >=2000 bp | seed_std | MCC GUE_plus/virus_species_40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val_cnn_de128_conv15_pool8_ntv3_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x8 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6623 | 0.6629 | 0.7002 | 0.6333 | 0.2812 | 0.0184 | 0.2812 |
| val_cnn_de128_conv15_pool8_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x8 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6570 | 0.6643 | 0.6914 | 0.6288 | 0.2809 | 0.0237 | 0.2809 |
| val_transformer_k3-4_w16-64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-3-4 w16-64-256 o0.5-0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6325 | 0.4914 | 0.6816 | 0.6484 | 0.4345 | 0.0101 | 0.4345 |
| val_transformer_k3-4-6_w16-64-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | transformer | k3-3-4-6 w16-64-256-0 o0.5-0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6304 | 0.4394 | 0.6736 | 0.6777 | 0.4250 | 0.0113 | 0.4250 |
| val_transformer_k3-4_w16-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-4 w16-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6293 | 0.4938 | 0.6797 | 0.6402 | 0.4470 | 0.0094 | 0.4470 |
| val_transformer_k3_w16-64_o0.5_de128_L2_H4_ffn4_rope | transformer | k3-3 w16-64 o0.5-0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6189 | 0.5009 | 0.6597 | 0.6337 | 0.4281 | 0.0091 | 0.4281 |
| val_transformer_k3_w16_o0.5_de128_L2_H4_ffn4_rope | transformer | k3 w16 o0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.6095 | 0.4981 | 0.6492 | 0.6226 | 0.4151 | 0.0106 | 0.4151 |
| val_transformer_k3-4_w64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | transformer | k3-4 w64-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5895 | 0.3194 | 0.6711 | 0.6240 | 0.4478 | 0.0090 | 0.4478 |
| val_transformer_k4_w256_o0.3_de128_L2_H4_ffn4_rope | transformer | k4 w256 o0.3 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5671 | 0.3178 | 0.6544 | 0.5823 | 0.4727 | 0.0074 | 0.4727 |
| val_transformer_k3_w64_o0.5_de128_L2_H4_ffn4_rope | transformer | k3 w64 o0.5 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5660 | 0.2893 | 0.6372 | 0.6157 | 0.4412 | 0.0097 | 0.4412 |
| val_cnn_de128_conv15_pool32_ntv3_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x32 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.5512 | 0.5937 | 0.5762 | 0.5140 | 0.2565 | 0.1216 | 0.2565 |
| val_cnn_de128_conv15_pool32_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x32 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.4344 | 0.5640 | 0.4551 | 0.3560 | 0.2472 | 0.1555 | 0.2472 |
| val_cnn_de128_conv15_pool128_ntv3_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x128 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.2625 | 0.3517 | 0.2617 | 0.2215 | 0.2531 | 0.1606 | 0.2531 |
| val_cnn_de128_conv15_pool128_L2_H4_ffn4_rope | cnn | one-hot conv15 pool x128 de128 | L2 H4 ffn4 rope | bf16 | 58 | True | 3 | 0.1403 | 0.2365 | 0.1439 | 0.0890 | 0.1625 | 0.1285 | 0.1625 |

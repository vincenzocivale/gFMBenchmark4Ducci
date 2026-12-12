# Validation MCC over all runs

Mean over datasets of the mean validation MCC across seeds; `seed_std` = mean per-dataset std across seeds; length bands by median training sequence length. Incomplete runs (fewer than 58 datasets) are marked `complete = False` and are not comparable.

| run | front_end_type | front_end | encoder | warmup_steps | precision | n_datasets | complete | seeds | MCC_all | MCC <60 bp | MCC 60-400 bp | MCC 400-2000 bp | MCC >=2000 bp | seed_std | MCC GUE_plus/virus_species_40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val_phase_k3-4-6_w16-256-0_o0.5-0.0_de128_p32_phase8bp-d32-k8_L2_H4_ffn4_rope | slkt nested + phase | k3-4-6 w16-256-0 o0.5-0.5-0.0 de128 p32 + phase 8bp d32 k8 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6637 | 0.5555 | 0.6922 | 0.6888 | 0.4796 | 0.0143 | 0.4796 |
| val_cnn_de128_conv15_pool8_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot simple conv15 pool x8 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6597 | 0.6516 | 0.6975 | 0.6336 | 0.3033 | 0.0093 | 0.3033 |
| val_cnn_de128_conv15_pool8_ntv3_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot ntv3 conv15 pool x8 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6487 | 0.6365 | 0.6795 | 0.6307 | 0.3513 | 0.0122 | 0.3513 |
| val_cnn_de128_conv15_pool32_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot simple conv15 pool x32 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6434 | 0.6339 | 0.6680 | 0.6348 | 0.2766 | 0.0147 | 0.2766 |
| val_nested_k3-4-6_w16-256-0_o0.5-0.0_de128_p32_L2_H4_ffn4_rope | slkt nested | k3-4-6 w16-256-0 o0.5-0.5-0.0 de128 p32 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6371 | 0.4499 | 0.6782 | 0.6832 | 0.4686 | 0.0116 | 0.4686 |
| val_cnn_de128_conv15_pool128_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot simple conv15 pool x128 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6370 | 0.6423 | 0.6477 | 0.6399 | 0.2479 | 0.0152 | 0.2479 |
| val_cnn_de128_conv15_pool32_ntv3_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot ntv3 conv15 pool x32 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6360 | 0.6231 | 0.6566 | 0.6312 | 0.3295 | 0.0163 | 0.3295 |
| val_transformer_k3-4_w16-64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-3-4 w16-64-256 o0.5-0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6325 | 0.4914 | 0.6816 | 0.6484 | 0.4345 | 0.0101 | 0.4345 |
| val_transformer_k3-4-6_w16-64-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | slkt | k3-3-4-6 w16-64-256-0 o0.5-0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6304 | 0.4394 | 0.6736 | 0.6777 | 0.4250 | 0.0113 | 0.4250 |
| val_transformer_k3-4-6_w16-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | slkt | k3-4-6 w16-256-0 o0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6301 | 0.4331 | 0.6753 | 0.6772 | 0.4323 | 0.0107 | 0.4323 |
| val_transformer_k3-4_w16-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-4 w16-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6293 | 0.4938 | 0.6797 | 0.6402 | 0.4470 | 0.0094 | 0.4470 |
| val_cnn_de128_conv15_pool128_ntv3_L2_H4_ffn4_rope_warmup1000 | cnn | one-hot ntv3 conv15 pool x128 de128 | L2 H4 ffn4 rope | 1000 | bf16 | 58 | True | 3 | 0.6292 | 0.6276 | 0.6398 | 0.6312 | 0.3253 | 0.0182 | 0.3253 |
| val_transformer_k3_w16-64_o0.5_de128_L2_H4_ffn4_rope | slkt | k3-3 w16-64 o0.5-0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6189 | 0.5009 | 0.6597 | 0.6337 | 0.4281 | 0.0091 | 0.4281 |
| val_transformer_k3_w16_o0.5_de128_L2_H4_ffn4_rope | slkt | k3 w16 o0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6095 | 0.4981 | 0.6492 | 0.6226 | 0.4151 | 0.0106 | 0.4151 |
| val_transformer_k3-4_w64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-4 w64-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5895 | 0.3194 | 0.6711 | 0.6240 | 0.4478 | 0.0090 | 0.4478 |
| val_transformer_k6_w0_o0.0_de128_L2_H4_ffn4_rope | slkt | k6 w0 o0.0 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5719 | 0.3253 | 0.6577 | 0.5886 | 0.4592 | 0.0090 | 0.4592 |
| val_transformer_k4_w256_o0.3_de128_L2_H4_ffn4_rope | slkt | k4 w256 o0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5671 | 0.3178 | 0.6544 | 0.5823 | 0.4727 | 0.0074 | 0.4727 |
| val_transformer_k3_w64_o0.5_de128_L2_H4_ffn4_rope | slkt | k3 w64 o0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5660 | 0.2893 | 0.6372 | 0.6157 | 0.4412 | 0.0097 | 0.4412 |

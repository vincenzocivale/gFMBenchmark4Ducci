# Validation MCC over all runs

Mean over datasets of the mean validation MCC across seeds; `seed_std` = mean per-dataset std across seeds; length bands by median training sequence length. Incomplete runs (fewer than 58 datasets) are marked `complete = False` and are not comparable.

| run | front_end_type | front_end | encoder | warmup_steps | precision | n_datasets | complete | seeds | MCC_all | MCC <60 bp | MCC 60-400 bp | MCC 400-2000 bp | MCC >=2000 bp | seed_std | MCC GUE_plus/virus_species_40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val_transformer_k3-4_w16-64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-3-4 w16-64-256 o0.5-0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6325 | 0.4914 | 0.6816 | 0.6484 | 0.4345 | 0.0101 | 0.4345 |
| val_transformer_k3-4-6_w16-64-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | slkt | k3-3-4-6 w16-64-256-0 o0.5-0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6304 | 0.4394 | 0.6736 | 0.6777 | 0.4250 | 0.0113 | 0.4250 |
| val_transformer_k3-4-6_w16-256-0_o0.5-0.3-0.0_de128_L2_H4_ffn4_rope | slkt | k3-4-6 w16-256-0 o0.5-0.3-0.0 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6301 | 0.4331 | 0.6753 | 0.6772 | 0.4323 | 0.0107 | 0.4323 |
| val_transformer_k3-4_w16-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-4 w16-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6293 | 0.4938 | 0.6797 | 0.6402 | 0.4470 | 0.0094 | 0.4470 |
| val_transformer_k3_w16-64_o0.5_de128_L2_H4_ffn4_rope | slkt | k3-3 w16-64 o0.5-0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6189 | 0.5009 | 0.6597 | 0.6337 | 0.4281 | 0.0091 | 0.4281 |
| val_transformer_k3_w16_o0.5_de128_L2_H4_ffn4_rope | slkt | k3 w16 o0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.6095 | 0.4981 | 0.6492 | 0.6226 | 0.4151 | 0.0106 | 0.4151 |
| val_transformer_k3-4_w64-256_o0.5-0.3_de128_L2_H4_ffn4_rope | slkt | k3-4 w64-256 o0.5-0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5895 | 0.3194 | 0.6711 | 0.6240 | 0.4478 | 0.0090 | 0.4478 |
| val_transformer_k4_w256_o0.3_de128_L2_H4_ffn4_rope | slkt | k4 w256 o0.3 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5671 | 0.3178 | 0.6544 | 0.5823 | 0.4727 | 0.0074 | 0.4727 |
| val_transformer_k3_w64_o0.5_de128_L2_H4_ffn4_rope | slkt | k3 w64 o0.5 de128 | L2 H4 ffn4 rope | 0 | bf16 | 58 | True | 3 | 0.5660 | 0.2893 | 0.6372 | 0.6157 | 0.4412 | 0.0097 | 0.4412 |

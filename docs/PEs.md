# Positional encodings (PE)

The PEs in `src/kmerbench/models/pe/`, grouped by where they act in the attention layer:

- **absolute**: a vector f(position) is added to the token embedding;
- **rotary**: queries and keys are rotated by an angle that depends on the position;
- **bias**: a scalar that depends on the distance between two tokens is added to the attention logits.

| PE | Family | Idea in one line | Paper |
|---|---|---|---|
| **sinusoidal** | absolute | sines and cosines at geometric frequencies: every position gets its own "fingerprint" | Vaswani et al. 2017, *Attention Is All You Need* |
| **learned** | absolute | a table of learned vectors, one per position (BERT style) | Devlin et al. 2019, *BERT* |
| **RoPE** | rotary (on q and k) | rotates q and k by an angle proportional to the position, so q·k depends on the distance | Su et al. 2021, *RoFormer* |
| **T5** | bias | one learned scalar per distance "bucket" (logarithmic buckets for large distances) | Raffel et al. 2020, *T5* |
| **ALiBi** | bias | fixed linear penalty: −slope × distance; used in DNABERT-2 | Press et al. 2022, *Train Short, Test Long* |
| **FIRE** | bias | a small learned MLP on the normalized distance; generalizes T5 and ALiBi | Li et al. 2024, *Functional Interpolation for Relative Positions Improves Long Context Transformers* |
| **Enformer** | bias | the distance expanded into basis functions (exponential, gamma, …) with learned weights | Avsec et al. 2021, *Enformer* (Nature Methods) |
| **CPE** | absolute, "conditional" | a depthwise convolution over neighbouring tokens generates the position from the content | Chu et al. 2023, *Conditional Positional Encodings for Vision Transformers* |
| **helix** | absolute, in bp | sine and cosine with a 10 bp period (the pitch of the DNA helix); the paper adds it to the per-nucleotide one-hot, here it is applied to the window centres | Shi, Kang, Yau 2026, *Helixpr: a helix-aware periodic representation of DNA sequence for enhancer identification* (BMC Bioinformatics) |
| **NoPE** | – | no positional encoding (control) | Kazemnejad et al. 2023, *The Impact of Positional Encoding on Length Generalization in Transformers* |

## Reading list

1. Dufter, Schmitt, Schütze 2022, *Position Information in Transformers: An Overview* (Computational Linguistics): survey, the basis for everything else.
2. RoFormer and ALiBi: the two modern references.
3. Enformer: the PE is a detail, but it is the "CNN → transformer" genomic model to compare against.
4. Zaheer et al. 2017, *Deep Sets* (theoretical justification of "window statistic → learned MLP") and Zeghidour et al. 2021, *LEAF* (ICLR; fixed vs learnable front-ends in audio).

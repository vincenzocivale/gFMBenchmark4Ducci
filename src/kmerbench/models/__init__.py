"""Model registry. Each model is one file in this package with
   INPUT = "slkt" | "onehot" | "both"               (what the model reads: SLKT window features, one-hot ids, or both)
   build(chans, n_classes, a, feats) -> nn.Module   (forward takes a batch and returns logits; with INPUT = "slkt" or "both"
                                                     the SLKT front-end is the attribute `frontend`)
   tag(a) -> str                                     (suffix of the output folder for the model's own options)
Add one line per model below."""


def registry():
    from . import cnn, flat, mixed, nested, phase, transformer
    return {"transformer": transformer, "cnn": cnn, "flat": flat, "nested": nested, "mixed": mixed, "phase": phase}

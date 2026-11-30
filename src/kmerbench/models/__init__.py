"""Model registry. Each model is one file in this package with
   build(chans, n_classes, a, feats) -> nn.Module   (forward takes a batch from slkt.get_batch and returns logits;
                                                     the SLKT front-end is the attribute `frontend`)
   tag(a) -> str                                     (suffix of the output folder for the model's own options)
Add one line per model below."""


def registry():
    from . import flat, transformer
    return {"flat": flat, "transformer": transformer}

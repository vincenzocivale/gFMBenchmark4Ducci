"""Model registry. A model is a module with build(chans, n_classes, a, feats) -> nn.Module whose forward takes a batch from
slkt.get_batch and returns logits, and whose SLKT front-end is the attribute `frontend`. Add one line per model."""


def registry():
    from . import flat
    return {"flat": flat.build}

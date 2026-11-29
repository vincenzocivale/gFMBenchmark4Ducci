"""PE registry. A new PE is one file in this package (a PE subclass decorated with @register("name"), see
base.py for the interface) plus one import line below."""
REGISTRY = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


def build_pe(name, de, dk, **kw):
    if name not in REGISTRY:
        raise ValueError(f"unknown PE '{name}', available: {sorted(REGISTRY)}")
    return REGISTRY[name](de, dk, **kw)


from . import none, sinusoidal, learned, rope, alibi, t5, enformer, cpe, helix, fire  # noqa: E402,F401  (one line per PE)

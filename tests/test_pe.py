import itertools

import pytest
import torch

from kmerbench.models.pe import REGISTRY, build_pe

DE, DK, T = 32, 16, 12
BATCH_PES = ["none", "sinusoidal", "learned", "rope", "alibi", "t5", "enformer", "cpe", "helix", "helix_random", "fire"]
BP_ONLY = {"enformer", "helix", "helix_random"}


def test_registry_lists_all_pes():
    assert set(BATCH_PES) == set(REGISTRY)
    with pytest.raises(ValueError):
        build_pe("nope", DE, DK)


@pytest.mark.parametrize("name,n_cls", list(itertools.product(BATCH_PES, [0, 1])))
def test_shapes(name, n_cls):
    pe, x, q, k = build_pe(name, DE, DK), torch.randn(2, T, DE), torch.randn(2, T, DK), torch.randn(2, T, DK)
    pos = torch.arange(T, dtype=torch.float32)
    assert pe.add(x, pos, n_cls).shape == x.shape
    q2, k2 = pe.rotate(q, k, pos)
    assert q2.shape == q.shape and k2.shape == k.shape
    b = pe.bias(pos, n_cls)
    assert b is None or b.shape == (T, T)
    pos_b = pos.repeat(2, 1) * 7                                                         # (B, T) positions in bp
    if pe.supports_bp:
        assert pe.add(x, pos_b, n_cls).shape == x.shape
        assert pe.bias(pos_b, n_cls) is None or pe.bias(pos_b, n_cls).shape == (2, T, T)


@pytest.mark.parametrize("name", ["rope", "alibi", "t5", "enformer", "fire"])
def test_relative_pe_shift_invariant(name):
    # attention logits between windows depend only on the position differences
    torch.manual_seed(0)
    pe = build_pe(name, DE, DK, **({"slope": 0.3} if name == "alibi" else {}))
    if name == "t5":
        torch.nn.init.normal_(pe.table.weight)
    if name == "enformer":
        torch.nn.init.normal_(pe.w)
    q, k = torch.randn(1, T, DK), torch.randn(1, T, DK)

    def logits(shift):
        pos = (torch.arange(T, dtype=torch.float32) * (11 if name == "enformer" else 1) + shift)   # enformer: bp scale
        qr, kr = pe.rotate(q, k, pos)
        b = pe.bias(pos)
        return qr @ kr.transpose(-1, -2) / DK ** 0.5 + (0 if b is None else b)

    assert torch.allclose(logits(0), logits(37), atol=1e-4)
    assert not torch.allclose(logits(0), q @ k.transpose(-1, -2) / DK ** 0.5, atol=1e-3)   # and the PE does something


def _old_rope(x, base=10000.0):
    # verbatim from kmer_attention/kmer_attention.py at 8e2f2f2 (position = index along L)
    L, d = x.shape[-2:]
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * inv_freq
    cos, sin = ang.cos().repeat(1, 2).to(x.dtype), ang.sin().repeat(1, 2).to(x.dtype)
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def test_rope_bit_identical_to_original():
    q, k = torch.randn(3, 20, DK), torch.randn(3, 20, DK)
    q2, k2 = build_pe("rope", DE, DK).rotate(q, k, torch.arange(20, dtype=torch.float32))
    assert torch.equal(q2, _old_rope(q)) and torch.equal(k2, _old_rope(k))


def test_cls_conventions():
    pos = torch.arange(T, dtype=torch.float32)
    x = torch.zeros(1, T, DE)
    for name in ("sinusoidal", "learned"):
        pe = build_pe(name, DE, DK)
        assert torch.equal(pe.add(x, pos, 1)[:, 0], x[:, 0])                         # absolute: CLS untouched
    for name in ("cpe", "helix", "helix_random"):
        pe = build_pe(name, DE, DK)
        assert torch.equal(pe.add(x + 1, pos, 1)[:, 0], x[:, 0] + 1)                 # CLS untouched
    for name in ("alibi", "t5", "enformer", "fire"):
        pe = build_pe(name, DE, DK)
        if name == "t5":
            torch.nn.init.normal_(pe.table.weight)
        if name == "enformer":
            torch.nn.init.normal_(pe.w)
        b = pe.bias(pos, 1)
        assert b[0].abs().sum() == 0 and b[:, 0].abs().sum() == 0                    # bias: CLS row and column zero
    q = torch.randn(1, T, DK)
    assert torch.allclose(build_pe("rope", DE, DK).rotate(q, q, pos)[0][:, 0], q[:, 0])   # rotary: CLS at position 0


def test_enformer_basis_grad_matches_autograd():
    pe = build_pe("enformer", DE, DK, n_basis=3)
    torch.nn.init.normal_(pe.w)
    pos = torch.rand(2, 6) * 100
    x = pos[..., None, :] - pos[..., :, None]
    ref = sum(pe.w[i] * pe._feat(x, i) for i in range(12))
    pe.bias(pos).sum().backward()
    g = pe.w.grad.clone(); pe.w.grad = None
    ref.sum().backward()
    assert torch.allclose(pe.bias(pos), ref.detach(), atol=1e-6) and torch.allclose(g, pe.w.grad, atol=1e-4)


def test_helix_and_control():
    a, b = build_pe("helix_random", DE, DK), build_pe("helix_random", DE, DK)
    assert a.period == b.period and abs(a.period - 10) >= 1 and build_pe("helix", DE, DK).period == 10
    assert build_pe("helix_random", DE, DK, seed=1).period != a.period
    pe = build_pe("helix", DE, DK)
    pos = torch.tensor([0.0, 10.0, 20.0])                                            # one period apart: same phase
    o = pe.add(torch.zeros(1, 3, DE), pos, 0)
    assert torch.allclose(o[:, 0], o[:, 1], atol=1e-5) and torch.allclose(o[:, 0], o[:, 2], atol=1e-5)


def test_cpe_is_translation_equivariant_and_ignores_padding():
    pe = build_pe("cpe", DE, DK)
    w = torch.randn(1, 8, DE)
    out = pe.add(w, None, 0)
    shifted = pe.add(torch.cat([torch.zeros(1, 1, DE), w[:, :-1]], 1), None, 0)      # interior outputs shift with the input
    assert torch.allclose(out[:, 1:-2] - w[:, 1:-2], shifted[:, 2:-1] - torch.cat([torch.zeros(1, 1, DE), w[:, :-1]], 1)[:, 2:-1], atol=1e-5)
    valid = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    w2 = w.clone(); w2[:, 4:] = 5.0
    assert torch.allclose(pe.add(w, None, 0, valid)[:, :4], pe.add(w2, None, 0, valid)[:, :4], atol=1e-6)

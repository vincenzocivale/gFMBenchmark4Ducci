import itertools

import pytest
import torch

from kmerbench.cli import main
from kmerbench.models.kmer_attention import KmerAttention
from kmerbench.pe import REGISTRY, build_pe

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


@pytest.mark.parametrize("name", ["alibi", "t5", "enformer", "fire"])
def test_bias_pe_needs_cls_bias_with_cls_pooling(name):
    # one layer + CLS pooling reads only the CLS row: with zero CLS bias a bias PE is the same model as `none`
    torch.manual_seed(0)
    x, mask = torch.rand(2, 7, 16), torch.ones(2, 1, 7, dtype=torch.bool)
    kw = {"slope": 0.5} if name == "alibi" else {}
    torch.manual_seed(1); base = KmerAttention(16, DE, DK, use_cls=True, pe="none")
    torch.manual_seed(1); zero = KmerAttention(16, DE, DK, use_cls=True, pe=name, pe_args=kw)
    torch.manual_seed(1); on = KmerAttention(16, DE, DK, use_cls=True, pe=name, pe_args={**kw, "cls_bias": True})
    if name == "t5":
        for m in (zero, on):
            torch.nn.init.normal_(m.pe.table.weight)
    if name == "enformer":
        for m in (zero, on):
            torch.nn.init.normal_(m.pe.w)
    p = (torch.arange(7.) * 16 + 8).expand(2, 7)                                    # bp centres (enformer needs them)
    assert torch.equal(base(x, mask, p)[:, 0], zero(x, mask, p)[:, 0])
    assert not torch.allclose(base(x, mask, p)[:, 0], on(x, mask, p)[:, 0], atol=1e-4)


def test_pe_does_not_shift_other_inits():
    torch.manual_seed(5); a = KmerAttention(16, DE, DK, pe="none"); ha = torch.rand(3)
    torch.manual_seed(5); b = KmerAttention(16, DE, DK, pe="learned"); hb = torch.rand(3)
    assert torch.equal(ha, hb) and torch.equal(a.Wq.weight, b.Wq.weight)


def test_none_is_permutation_equivariant():
    torch.manual_seed(0)
    x, mask = torch.rand(2, 7, 16), torch.ones(2, 1, 7, dtype=torch.bool)
    perm = torch.randperm(7)
    m = KmerAttention(16, DE, DK, pe="none").eval()
    assert torch.allclose(m(x, mask)[:, perm], m(x[:, perm], mask), atol=1e-5)
    c = KmerAttention(16, DE, DK, use_cls=True, pe="none").eval()                    # CLS output invariant to the window order
    assert torch.allclose(c(x, mask)[:, 0], c(x[:, perm], mask)[:, 0], atol=1e-5)
    r = KmerAttention(16, DE, DK, use_cls=True, pe="rope").eval()                    # a PE breaks it
    assert not torch.allclose(r(x, mask)[:, 0], r(x[:, perm], mask)[:, 0], atol=1e-5)


@pytest.mark.parametrize("name", BATCH_PES)
@pytest.mark.parametrize("unit", ["index", "bp"])
def test_layer_forward_with_padding(name, unit):
    if unit == "index" and name in BP_ONLY:
        with pytest.raises(ValueError):
            KmerAttention(16, DE, DK, use_cls=True, pe=name)(torch.rand(1, 5, 16), torch.ones(1, 1, 5, dtype=torch.bool))
        return
    x = torch.rand(2, 5, 16)
    mask = torch.tensor([[[1, 1, 1, 1, 1]], [[1, 1, 1, 0, 0]]], dtype=torch.bool)
    pos = torch.tensor([[8., 24, 40, 56, 72], [8., 24, 40, 0, 0]]) if unit == "bp" else None
    m = KmerAttention(16, DE, DK, use_cls=True, pe=name, pe_args={"slope": 0.1} if name == "alibi" else None)
    if unit == "bp" and not m.pe.supports_bp:
        with pytest.raises(ValueError):
            m(x, mask, pos)
        return
    out = m(x, mask, pos)
    assert out.shape == (2, 6, DE) and torch.isfinite(out).all()
    out[:, 0].sum().backward()
    # padding windows do not influence the CLS output
    x2 = x.clone(); x2[1, 3:] = 9.0
    assert torch.allclose(m(x2, mask, pos)[1, 0], m(x, mask, pos)[1, 0], atol=1e-5)


def test_dry_run(capsys):
    main(["run", "--config", "configs/reference.yaml", "--pe", "alibi", "--pe-arg", "slope=0.5", "--datasets", "iDNA_ABF/5mC", "--dry-run"])
    out = capsys.readouterr().out
    assert "output folder: results/supervised_k4-3_w256-16_o0.3-0.5_cls_alibi-slope-0.5_standard_embmlp_noN_concat" in out
    assert '"slope": 0.5' in out and "iDNA_ABF/5mC" in out and "(256 k-mers)" in out
    main(["run", "--config", "configs/reference.yaml", "--datasets", "iDNA_ABF/5mC", "--dry-run"])
    assert "supervised_k4-3_w256-16_o0.3-0.5_cls_rope_standard_embmlp_noN_concat\n" in capsys.readouterr().out
    main(["run", "--config", "configs/flat.yaml", "--datasets", "x", "--dry-run"])
    assert "_noN_concat_flat\n" in capsys.readouterr().out
    main(["pes"])
    assert "t5" in capsys.readouterr().out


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

"""CPU tests for linear_fix.py. comfy is not imported: FakeLinear has the attributes of
comfy.ops.disable_weight_init.Linear, and FakeAdapter mimics CastBiasWeightContext in two ways:
  - "copy": every call yields a new weight tensor (cast_to(copy=True) plus weight_function);
  - "resident": always the same tensor (a weight already resident in VRAM).
"""
import contextlib
import gc
import logging

import pytest
import torch
import torch.nn.functional as F

import linear_fix as L


class FakeLinear(torch.nn.Linear):
    comfy_cast_weights = False
    weight_function = []
    bias_function = []


class FakeAdapter(L.Adapter):
    def __init__(self, mode="copy"):
        self.mode = mode
        self.inside = False
        self.ops = 0
        self._resident = {}

    def run_every_op(self):
        self.ops += 1

    def uses_cast(self, m):
        return m.comfy_cast_weights or len(m.weight_function) > 0 or len(m.bias_function) > 0

    @contextlib.contextmanager
    def cast_context(self, m, x):
        if self.mode == "resident":
            w = self._resident.setdefault(id(m), m.weight.detach().clone())
        else:
            w = m.weight.detach().clone()
        for f in m.weight_function:
            w = f(w)
        b = None if m.bias is None else m.bias.detach().clone()
        self.inside = True
        try:
            yield w, b
        finally:
            self.inside = False


def install(m, cache, adapter):
    """What ModelPatcher.patch_model does: set the forward as an instance attribute."""
    original = m.forward
    m.forward = L.make_forward(m, cache, adapter)
    return original


def error_bound(x, w, b):
    """Bound on |a - b| for two fp32 matmuls that sum in different orders.

    Each satisfies |fl(x.w) - x.w| <= g_K |x|.|w| with g_K = K u / (1 - K u), u = 2^-24, so their difference is at
    most 2 g_K (|x| @ |w|.T). The bias adds at most one rounding (u |y|) to each."""
    u = 2.0 ** -24
    k = w.shape[1]
    g = k * u / (1 - k * u)
    bound = 2 * g * (x.abs().reshape(-1, k) @ w.abs().t())
    if b is not None:
        bound = bound + 2 * u * (x.reshape(-1, k) @ w.t() + b).abs()
    return bound.reshape(*x.shape[:-1], w.shape[0])


def check(y, x, w, b):
    ref = F.linear(x, w, b)
    assert y.shape == ref.shape and y.dtype == ref.dtype
    assert bool(((y - ref).abs() <= error_bound(x, w, b) + 1e-30).all()), float((y - ref).abs().max())


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(0)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("x_shape", [(37, 256), (2, 1, 3, 5, 256)])
@pytest.mark.parametrize("mode", ["no_cast", "copy", "resident"])
def test_matches_f_linear_fp32(bias, x_shape, mode, gen):
    m = FakeLinear(256, 96, bias=bias)
    m.comfy_cast_weights = mode != "no_cast"
    c, a = L.Cache(), FakeAdapter("resident" if mode == "resident" else "copy")
    install(m, c, a)
    x = torch.randn(x_shape, generator=gen)
    with torch.no_grad():
        y = m(x)
    check(y, x, m.weight.detach(), None if m.bias is None else m.bias.detach())
    assert a.ops == 1


def test_inference_mode(gen):
    # inference_mode tensors have no _version
    m = FakeLinear(512, 64, bias=True)
    m.comfy_cast_weights = True
    c, a = L.Cache(), FakeAdapter("resident")
    install(m, c, a)
    x = torch.randn(4, 9, 512, generator=gen)
    with torch.inference_mode():
        y1, y2 = m(x), m(x)
    check(y1, x, m.weight.detach(), m.bias.detach())
    assert torch.equal(y1, y2)
    assert c.entry(m).builds == 1


def test_matmul_runs_inside_cast_context(gen):
    m = FakeLinear(64, 32)
    m.comfy_cast_weights = True
    c, a = L.Cache(), FakeAdapter("copy")
    install(m, c, a)
    seen = []
    original = c.linear

    def spy(*args):
        seen.append(a.inside)
        return original(*args)

    c.linear = spy
    with torch.no_grad():
        m(torch.randn(3, 64, generator=gen))
    assert seen == [True]


def test_stable_weight_is_transposed_once(gen):
    m = FakeLinear(128, 48, bias=True)
    c, a = L.Cache(), FakeAdapter()
    install(m, c, a)
    x = torch.randn(10, 128, generator=gen)
    with torch.no_grad():
        ys = [m(x) for _ in range(5)]
    e = c.entry(m)
    assert e.builds == 1 and e.hits == 4 and not e.disabled
    for y in ys:
        check(y, x, m.weight.detach(), m.bias.detach())
    assert e.wt.is_contiguous() and e.wt.shape == (128, 48)


def test_stable_resident_weight_through_cast_path(gen):
    m = FakeLinear(128, 48)
    m.comfy_cast_weights = True
    c, a = L.Cache(), FakeAdapter("resident")
    install(m, c, a)
    with torch.no_grad():
        for _ in range(4):
            m(torch.randn(6, 128, generator=gen))
    assert c.entry(m).builds == 1


def test_weight_that_always_changes_is_disabled_after_two_misses(gen, caplog):
    m = FakeLinear(128, 40, bias=True)
    m.comfy_cast_weights = True  # copy mode: a new tensor on every call, as with a LoRA applied on the fly
    m.weight_function = [lambda w: w * 1.5]
    c, a = L.Cache(), FakeAdapter("copy")
    install(m, c, a)
    x = torch.randn(7, 128, generator=gen)
    w_eff = m.weight.detach() * 1.5
    with caplog.at_level(logging.WARNING, logger="gfx12_linear_fix"), torch.no_grad():
        for i in range(6):
            check(m(x), x, w_eff, m.bias.detach())
            e = c.entry(m)
            if i == 0:
                assert e.builds == 1 and not e.disabled
            elif i == 1:
                assert e.misses == 1 and e.builds == 2 and not e.disabled
            else:
                assert e.disabled and e.wt is None and e.builds == 2
    warnings = [r for r in caplog.records if "changes on every call" in r.getMessage()]
    assert len(warnings) == 1


def test_disabled_survives_release_and_reset_reenables(gen):
    m = FakeLinear(64, 16)
    m.comfy_cast_weights = True
    c, a = L.Cache(), FakeAdapter("copy")
    install(m, c, a)
    x = torch.randn(2, 64, generator=gen)
    with torch.no_grad():
        for _ in range(3):
            m(x)
    assert c.entry(m).disabled
    c.release([m])
    assert c.entry(m).disabled
    c.reset(m)
    assert not c.entry(m).disabled


def test_one_off_weight_change_rebuilds(gen):
    m = FakeLinear(96, 32, bias=True)
    c, a = L.Cache(), FakeAdapter()
    install(m, c, a)
    x = torch.randn(5, 96, generator=gen)
    with torch.no_grad():
        m(x)
        m(x)
        # new Parameter, as comfy.utils.set_attr_param does when a LoRA is patched in
        m.weight = torch.nn.Parameter(m.weight.detach() + 0.25 * torch.randn(m.weight.shape, generator=gen),
                                      requires_grad=False)
        check(m(x), x, m.weight.detach(), m.bias.detach())
        m(x)
        e = c.entry(m)
        assert e.builds == 2 and e.misses == 0 and not e.disabled
        # same object written in place, as comfy.utils.copy_to_param does: _version changes
        m.weight.copy_(m.weight * -0.5)
        check(m(x), x, m.weight.detach(), m.bias.detach())
        m(x)
        assert e.builds == 3 and e.misses == 0 and not e.disabled


def test_release_frees_and_rebuild_is_not_a_miss(gen):
    m1, m2 = FakeLinear(128, 64), FakeLinear(128, 32)
    c, a = L.Cache(), FakeAdapter()
    for m in (m1, m2):
        install(m, c, a)
    x = torch.randn(3, 128, generator=gen)
    with torch.no_grad():
        m1(x)
        m2(x)
    assert c.cached_bytes() == (128 * 64 + 128 * 32) * 4
    assert c.release([m1]) == 128 * 64 * 4
    assert c.entry(m1).wt is None and c.entry(m2).wt is not None
    c.release()
    assert c.cached_bytes() == 0
    with torch.no_grad():
        check(m1(x), x, m1.weight.detach(), m1.bias.detach())
    assert c.entry(m1).builds == 2 and c.entry(m1).misses == 0


def test_entry_dies_with_module(gen):
    c, a = L.Cache(), FakeAdapter()
    m = FakeLinear(64, 16)
    install(m, c, a)
    with torch.no_grad():
        m(torch.randn(2, 64, generator=gen))
    assert c.cached_bytes() > 0
    del m
    gc.collect()
    assert c.cached_bytes() == 0 and len(c._entries) == 0


def test_restoring_original_forward(gen):
    m = FakeLinear(64, 16)
    c, a = L.Cache(), FakeAdapter()
    original = install(m, c, a)
    assert getattr(m.forward, L.PATCH_MARK, False)
    m.forward = original
    x = torch.randn(4, 64, generator=gen)
    with torch.no_grad():
        torch.testing.assert_close(m(x), F.linear(x, m.weight, m.bias), rtol=0, atol=0)
    assert c.entry(m).builds == 0


@pytest.mark.parametrize("n,rows", [(2048, 256), (300, 256), (5, 256), (64, 7)])
def test_blocked_transpose_is_exact(n, rows, gen):
    w = torch.randn(n, 96, generator=gen).to(torch.bfloat16)
    wt = L.transpose(w, rows)
    assert wt.is_contiguous() and torch.equal(wt, w.t())


def test_unsupported_cases_go_to_f_linear(gen):
    c = L.Cache()
    m = FakeLinear(32, 8)
    x = torch.randn(3, 32, generator=gen)
    w, b = m.weight.detach(), m.bias.detach()
    with pytest.raises(RuntimeError):  # dtype mismatch: F.linear raises, nothing is cached
        c.linear(m, x.double(), w, b)
    y = c.linear(m, x.requires_grad_(), m.weight, m.bias)  # autograd: not cached
    assert y.requires_grad and c.entry(m).wt is None
    assert not L.Cache.supported(x.detach(), w[0], None)


class _MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = FakeLinear(64, 256, bias=False)
        self.layer2 = FakeLinear(4096, 64, bias=False)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _MLP()
        self.proj = FakeLinear(8192, 8, bias=False)
        self.odd = FakeLinear(6144, 8, bias=False)


class _Model(torch.nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(n))
        self.final = torch.nn.Linear(4096, 8)  # not a ComfyUI Linear


def test_select_layers():
    model = _Model()
    is_comfy = lambda m: isinstance(m, FakeLinear)  # noqa: E731
    names = [n for n, _ in L.select_layers(model, is_comfy)]
    assert names == [f"blocks.{i}.{p}" for i in range(3) for p in ("mlp.layer2", "proj")]
    assert L.select_layers(model, lambda m: False) == []


def test_reserve_only_without_buffer_uses_f_linear(gen):
    m = FakeLinear(128, 32)
    c, a = L.Cache(reserve_only=True), FakeAdapter()
    install(m, c, a)
    x = torch.randn(4, 128, generator=gen)
    with torch.no_grad():
        y = m(x)
    torch.testing.assert_close(y, F.linear(x, m.weight, m.bias), rtol=0, atol=0)
    e = c.entry(m)
    assert e.builds == 0 and e.wt is None and e.unreserved_calls == 1


def test_reserve_only_fills_the_reserved_buffer(gen):
    m = FakeLinear(128, 32, bias=True)
    c, a = L.Cache(reserve_only=True), FakeAdapter()
    install(m, c, a)
    assert c.reserve([m], torch.float32, "cpu") == 128 * 32 * 4
    e = c.entry(m)
    ptr = e.wt.data_ptr()
    assert not e.filled()
    x = torch.randn(4, 128, generator=gen)
    with torch.no_grad():
        check(m(x), x, m.weight.detach(), m.bias.detach())
        assert e.filled() and e.wt.data_ptr() == ptr and e.builds == 1
        m.weight = torch.nn.Parameter(m.weight.detach() * 2, requires_grad=False)
        check(m(x), x, m.weight.detach(), m.bias.detach())
        assert e.wt.data_ptr() == ptr and e.builds == 2 and not e.disabled
    assert c.reserve([m], torch.float32, "cpu") == 0 and e.wt.data_ptr() == ptr
    c.release([m])
    with torch.no_grad():
        m(x)
    assert e.wt is None and e.unreserved_calls == 1


def test_reserve_only_other_dtype_does_not_use_buffer(gen):
    m = FakeLinear(64, 16)
    c, a = L.Cache(reserve_only=True), FakeAdapter()
    install(m, c, a)
    c.reserve([m], torch.bfloat16, "cpu")  # the effective weight is fp32
    x = torch.randn(3, 64, generator=gen)
    with torch.no_grad():
        torch.testing.assert_close(m(x), F.linear(x, m.weight, m.bias), rtol=0, atol=0)
    assert c.entry(m).unreserved_calls == 1 and c.entry(m).builds == 0


def test_reserve_skips_disabled(gen):
    m = FakeLinear(64, 16)
    c = L.Cache(reserve_only=True)
    c.entry(m).disabled = True
    assert c.reserve([m], torch.float32, "cpu") == 0 and c.entry(m).wt is None

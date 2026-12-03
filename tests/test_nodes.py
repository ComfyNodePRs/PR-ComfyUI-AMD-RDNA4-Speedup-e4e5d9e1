"""nodes.py against stand-ins for comfy.ops, comfy.patcher_extension, comfy.sd and ModelPatcher."""
import importlib
import sys
import types

import pytest
import torch


class CastWeightBiasOp:
    comfy_cast_weights = False
    weight_function = []
    bias_function = []


class ComfyLinear(torch.nn.Linear, CastWeightBiasOp):
    pass


class OwnForwardLinear(ComfyLinear):  # like the mixed precision ops
    def forward(self, x):
        return super().forward(x)


@pytest.fixture
def nodes(monkeypatch):
    comfy = types.ModuleType("comfy")
    ops = types.ModuleType("comfy.ops")
    ops.run_every_op = lambda: None
    ops.CastWeightBiasOp = CastWeightBiasOp
    ops.disable_weight_init = types.SimpleNamespace(Linear=types.SimpleNamespace(forward=ComfyLinear.forward))
    ops.CastBiasWeightContext = None
    pe = types.ModuleType("comfy.patcher_extension")
    pe.PatcherInjection = lambda inject, eject: types.SimpleNamespace(inject=inject, eject=eject)
    pe.CallbacksMP = types.SimpleNamespace(ON_DETACH="on_detach", ON_PRE_RUN="on_pre_run")
    comfy.ops, comfy.patcher_extension = ops, pe
    for name, mod in (("comfy", comfy), ("comfy.ops", ops), ("comfy.patcher_extension", pe)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "nodes", raising=False)
    return importlib.import_module("nodes")


class FakePatcher:
    def __init__(self, model):
        self.model = types.SimpleNamespace(diffusion_model=model, manual_cast_dtype=None)
        self.object_patches = {}
        self.injections = {}
        self.callbacks = {}
        self.load_device = torch.device("cpu")

    def get_model_object(self, name):
        return getattr(self.model, name)

    def add_object_patch(self, key, fn):
        self.object_patches[key] = fn

    def set_injections(self, key, injections):
        self.injections[key] = injections

    def add_callback_with_key(self, kind, key, fn):
        self.callbacks.setdefault(kind, []).append(fn)

    def model_dtype(self):
        return torch.float32


def make_model():
    m = torch.nn.Module()
    m.a = ComfyLinear(4096, 8)
    m.b = ComfyLinear(64, 8)
    m.c = OwnForwardLinear(8192, 8)
    return m


def test_patch_selects_standard_linears_only(nodes):
    p = FakePatcher(make_model())
    assert nodes.patch(p) == 1
    assert list(p.object_patches) == ["diffusion_model.a.forward"]
    assert len(p.injections["gfx12_linear_fix"]) == 1
    assert len(p.callbacks["on_pre_run"]) == 1 and len(p.callbacks["on_detach"]) == 1


def test_patch_twice_adds_nothing(nodes):
    p = FakePatcher(make_model())
    nodes.patch(p)
    assert nodes.patch(p) == 1
    assert len(p.injections["gfx12_linear_fix"]) == 1 and len(p.callbacks["on_pre_run"]) == 1


def test_reserve_and_release_callbacks(nodes):
    model = make_model()
    p = FakePatcher(model)
    nodes.patch(p)
    p.callbacks["on_pre_run"][0](p)
    assert nodes.CACHE.entry(model.a).wt.shape == (4096, 8)
    p.injections["gfx12_linear_fix"][0].eject(p)
    assert nodes.CACHE.entry(model.a).wt is None


def test_node_leaves_model_alone_off_gfx12(nodes):
    class Model:
        load_device = torch.device("cpu")

        def clone(self):
            raise AssertionError("should not be cloned")

    m = Model()
    assert nodes.Gfx12LinearFix().apply(m, only_on_gfx12=True) == (m,)


def test_load_hook_needs_env_var(nodes):
    sd = types.SimpleNamespace(load_diffusion_model_state_dict=lambda: None, load_state_dict_guess_config=lambda: ())
    original = sd.load_diffusion_model_state_dict
    assert not nodes.install_load_hook(env={}, sd=sd)
    assert sd.load_diffusion_model_state_dict is original
    assert nodes.install_load_hook(env={"GFX12_LINEAR_FIX": "1"}, sd=sd)
    wrapped = sd.load_diffusion_model_state_dict
    assert wrapped is not original
    nodes.install_load_hook(env={"GFX12_LINEAR_FIX": "1"}, sd=sd)
    assert sd.load_diffusion_model_state_dict is wrapped  # not wrapped twice


def test_load_hook_never_breaks_loading(nodes, monkeypatch):
    monkeypatch.setattr(nodes, "affected_gpu", lambda device: True)
    broken = types.SimpleNamespace(load_device="cuda")  # no get_model_object: patch() raises
    sd = types.SimpleNamespace(load_diffusion_model_state_dict=lambda: broken,
                               load_state_dict_guess_config=lambda: (broken, None))
    nodes.install_load_hook(env={"GFX12_LINEAR_FIX": "on"}, sd=sd)
    assert sd.load_diffusion_model_state_dict() is broken
    assert sd.load_state_dict_guess_config()[0] is broken

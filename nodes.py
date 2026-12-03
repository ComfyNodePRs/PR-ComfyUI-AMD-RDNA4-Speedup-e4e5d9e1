"""ComfyUI side: the node, the patch and the optional load hook.

Each selected Linear gets its `forward` replaced through ModelPatcher.add_object_patch, so the module tree,
parameter names (LoRA keys), state_dict and ComfyUI's own walk over named_modules() stay as they were.
unpatch_model restores the original forward.

The effective weight comes from the same path as comfy.ops Linear.forward (run_every_op, then
CastBiasWeightContext when the layer casts or has weight/bias functions), so LoRA, casts and offload behave
the same.
"""
import functools
import logging
import os

import torch

import comfy.ops
import comfy.patcher_extension

try:
    from .linear_fix import PATCH_MARK, Adapter, Cache, make_forward, select_layers
except ImportError:  # imported as a top-level module (tests)
    from linear_fix import PATCH_MARK, Adapter, Cache, make_forward, select_layers

log = logging.getLogger("gfx12_linear_fix")

# One cache per process: clones of the same model share W.T per module.
CACHE = Cache(reserve_only=True)
_LINEAR_FORWARD = comfy.ops.disable_weight_init.Linear.forward
_KEY = "gfx12_linear_fix"
ENV_VAR = "GFX12_LINEAR_FIX"
_HOOK_MARK = "__gfx12_linear_fix_hook__"


class ComfyAdapter(Adapter):
    def run_every_op(self):
        comfy.ops.run_every_op()

    def uses_cast(self, m):
        # same condition as comfy.ops.disable_weight_init.Linear.forward
        return m.comfy_cast_weights or len(m.weight_function) > 0 or len(m.bias_function) > 0

    def cast_context(self, m, x):
        return comfy.ops.CastBiasWeightContext(m, x, offloadable=True)


ADAPTER = ComfyAdapter()


def is_comfy_linear(m):
    # A ComfyUI Linear without its own forward (mixed precision / quantized ops have one).
    return isinstance(m, comfy.ops.CastWeightBiasOp) and type(m).forward is _LINEAR_FORWARD


def gpu_arch(device):
    if not torch.cuda.is_available() or torch.version.hip is None:
        return None
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0]


def affected_gpu(device):
    arch = gpu_arch(device)
    return arch is not None and arch.startswith("gfx12")


def patch(m):
    """Patch the ModelPatcher `m` in place. Returns the number of patched layers (new or already patched).
    Layers that already carry this patch are left alone, so applying it twice is harmless."""
    diffusion = m.get_model_object("diffusion_model")
    chosen = select_layers(diffusion, is_comfy_linear)
    modules = []
    for name, mod in chosen:
        key = f"diffusion_model.{name}.forward"
        if getattr(m.object_patches.get(key), PATCH_MARK, False):
            continue
        CACHE.reset(mod, name)
        m.add_object_patch(key, make_forward(mod, CACHE, ADAPTER))
        modules.append(mod)
    if not modules:
        return len(chosen)

    def release(*_args):
        CACHE.release(modules)

    def reserve(patcher):
        # ON_PRE_RUN runs after load_models_gpu and before the first step, with no sampling kernels in flight.
        dtype = getattr(patcher.model, "manual_cast_dtype", None) or patcher.model_dtype()
        CACHE.reserve(modules, dtype, patcher.load_device)

    previous = list(m.injections.get(_KEY, []))
    m.set_injections(_KEY, previous + [
        comfy.patcher_extension.PatcherInjection(inject=lambda p: None, eject=release)])
    m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_DETACH, _KEY, release)
    m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, _KEY, reserve)
    return len(chosen)


class Gfx12LinearFix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "only_on_gfx12": ("BOOLEAN", {"default": True,
                                          "tooltip": "Do nothing unless the model runs on a ROCm gfx12 GPU."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "advanced/model"
    DESCRIPTION = ("Runs Linear layers with in_features a multiple of 4096 as x @ W.T with a cached contiguous "
                   "W.T, avoiding a slow hipBLASLt path on RDNA 4. Same output bits, more VRAM.")

    def apply(self, model, only_on_gfx12):
        if only_on_gfx12 and not affected_gpu(model.load_device):
            log.info("gfx12 linear fix: %s is not a ROCm gfx12 GPU, model left unchanged", model.load_device)
            return (model,)
        m = model.clone()
        n = patch(m)
        log.info("gfx12 linear fix: %d layers patched", n)
        return (m if n else model,)


def _apply_on_load(patcher):
    if patcher is None or not affected_gpu(patcher.load_device):
        return
    n = patch(patcher)
    if n:
        log.info("gfx12 linear fix: %d layers patched on load", n)


def _wrap(fn, extract):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        try:
            _apply_on_load(extract(result))
        except Exception:
            log.exception("gfx12 linear fix: could not patch the loaded model; it is used unpatched")
        return result

    setattr(wrapper, _HOOK_MARK, True)
    return wrapper


def install_load_hook(env=None, sd=None):
    """With GFX12_LINEAR_FIX=1, patch every diffusion model loaded by UNETLoader or CheckpointLoaderSimple.
    Returns True if the hook was installed."""
    value = (os.environ if env is None else env).get(ENV_VAR, "").strip().lower()
    if value not in ("1", "true", "yes", "on"):
        return False
    if sd is None:
        import comfy.sd as sd
    targets = (("load_diffusion_model_state_dict", lambda r: r),
               ("load_state_dict_guess_config", lambda r: r[0] if isinstance(r, tuple) and r else None))
    for name, extract in targets:
        fn = getattr(sd, name, None)
        if fn is None:
            log.warning("gfx12 linear fix: comfy.sd.%s not found, not hooked", name)
        elif not getattr(fn, _HOOK_MARK, False):
            setattr(sd, name, _wrap(fn, extract))
    log.info("gfx12 linear fix: load hook installed (%s=%s)", ENV_VAR, value)
    return True


NODE_CLASS_MAPPINGS = {"Gfx12LinearFix": Gfx12LinearFix}
NODE_DISPLAY_NAME_MAPPINGS = {"Gfx12LinearFix": "gfx12 Linear Fix (RDNA 4)"}

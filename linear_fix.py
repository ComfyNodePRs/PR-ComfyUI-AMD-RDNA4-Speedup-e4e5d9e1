"""Compute y = x @ W.T as torch.mm(x, Wt), with Wt = W.T stored contiguous and cached per layer.

On gfx1200, hipBLASLt runs the TN GEMM behind F.linear at about half speed when in_features is a multiple
of 4096 (https://github.com/ROCm/rocm-libraries/issues/17180). The NN form with a contiguous W.T runs at full
speed and gives the same bits. Transposing W on every call costs more than it saves, so W.T is cached.

This module does not import comfy, so it can be tested on the CPU. The ComfyUI side (how the effective weight
is obtained) is plugged in through an `Adapter`; see nodes.py.

Cache rules, one entry per Linear module:
  - the key is the effective weight tensor (by weakref identity), its data_ptr, shape, strides, dtype, device
    and _version (tensors created under inference_mode have no _version);
  - hit: reuse Wt;
  - miss: rebuild Wt (a LoRA was applied, for example);
  - two misses in a row: the weight changes on every call (LoRA computed on the fly, per-call cast), so the
    layer goes back to F.linear for good and a warning is logged once.
"""
from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field
from typing import Callable, ContextManager

import torch
import torch.nn.functional as F

log = logging.getLogger("gfx12_linear_fix")

MISSES_TO_DISABLE = 2
TRANSPOSE_BLOCK_ROWS = 256
STRIDE_MULTIPLE = 4096


def transpose(w: torch.Tensor, rows: int = TRANSPOSE_BLOCK_ROWS, out: torch.Tensor | None = None) -> torch.Tensor:
    """Contiguous W.T of shape [K, N], copied in blocks of `rows` rows of W (into `out` if given).

    On gfx1200, w.t().contiguous() of a [2048, 8192] bf16 weight takes about 22 ms because the transposed copy
    hits the same stride problem; in blocks of 256 rows it takes about 0.6 ms, with the same result.
    """
    n, k = w.shape
    if out is None:
        out = torch.empty((k, n), dtype=w.dtype, device=w.device)
    for i in range(0, n, rows):
        out[:, i:i + rows].copy_(w[i:i + rows].t())
    return out


def weight_key(w: torch.Tensor) -> tuple:
    try:
        version = w._version
    except RuntimeError:  # inference_mode tensor
        version = None
    return (w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.dtype, w.device, version)


@dataclass
class Entry:
    ref: weakref.ref | None = None   # effective weight that wt was built from
    key: tuple | None = None         # None: wt holds no valid W.T yet
    wt: torch.Tensor | None = None   # [K, N] buffer
    misses: int = 0                  # consecutive cache misses
    disabled: bool = False
    warned: bool = False
    builds: int = 0
    hits: int = 0
    unreserved_calls: int = 0        # calls that went to F.linear because no buffer was reserved
    name: str = field(default="?")

    def matches(self, w: torch.Tensor, key: tuple) -> bool:
        return self.ref is not None and self.ref() is w and self.key == key

    def filled(self) -> bool:
        return self.wt is not None and self.key is not None

    def buffer_fits(self, w: torch.Tensor) -> bool:
        b = self.wt
        return b is not None and b.shape == (w.shape[1], w.shape[0]) and b.dtype == w.dtype and b.device == w.device

    def drop(self):
        self.ref = self.key = self.wt = None
        self.misses = 0


class Cache:
    """W.T buffers per module. Entries die with their module."""

    def __init__(self, transpose_fn: Callable[..., torch.Tensor] = transpose, reserve_only: bool = False):
        """reserve_only=True (what the ComfyUI node uses): forward never allocates. Buffers are allocated by
        `reserve()` before sampling starts and forward only fills them; a layer without a buffer falls back to
        F.linear. Allocating ~1 GiB in the middle of sampling, outside the budget ComfyUI computed when it loaded
        the model, caused intermittent hipErrorLaunchFailure on gfx1200."""
        self.transpose = transpose_fn
        self.reserve_only = reserve_only
        self.total_builds = 0
        self._entries: "weakref.WeakKeyDictionary[torch.nn.Module, Entry]" = weakref.WeakKeyDictionary()

    def entry(self, module: torch.nn.Module, name: str | None = None) -> Entry:
        e = self._entries.get(module)
        if e is None:
            e = Entry(name=name or type(module).__name__)
            self._entries[module] = e
        elif name:
            e.name = name
        return e

    def reset(self, module, name=None):
        """The node was applied again to this module: forget an earlier decision to disable it."""
        e = self.entry(module, name)
        e.drop()
        e.disabled = False
        e.warned = False

    def reserve(self, modules, dtype, device) -> int:
        """Allocate (without filling) the [in_features, out_features] buffer of each enabled module.
        Returns the number of newly allocated bytes."""
        device = torch.device(device)
        pending = []
        for m in modules:
            e = self.entry(m)
            shape = (m.in_features, m.out_features)
            if e.disabled:
                continue
            if e.wt is not None and tuple(e.wt.shape) == shape and e.wt.dtype == dtype and e.wt.device == device:
                continue
            pending.append((e, shape))
        if not pending:
            return 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        allocated = 0
        for e, shape in pending:
            e.wt = torch.empty(shape, dtype=dtype, device=device)
            e.ref = e.key = None
            allocated += e.wt.numel() * e.wt.element_size()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        log.info("gfx12 linear fix: reserved %.1f MiB for W.T (%d layers)", allocated / 2**20, len(pending))
        return allocated

    def release(self, modules=None) -> int:
        """Free the cached W.T of `modules` (or of all). Keeps `disabled`."""
        targets = list(self._entries.values()) if modules is None else \
            [self._entries[m] for m in modules if m in self._entries]
        freed = 0
        for e in targets:
            if e.wt is not None:
                freed += e.wt.numel() * e.wt.element_size()
            e.drop()
        if freed:
            log.info("gfx12 linear fix: freed %.1f MiB of cached W.T", freed / 2**20)
        return freed

    def cached_bytes(self) -> int:
        return sum(e.wt.numel() * e.wt.element_size() for e in self._entries.values() if e.wt is not None)

    @staticmethod
    def supported(x, w, b) -> bool:
        """Cases this module handles. Everything else goes to F.linear unchanged."""
        if type(w) not in (torch.Tensor, torch.nn.Parameter) or type(x) is not torch.Tensor:
            return False  # quantized tensors and other subclasses keep their own path
        if b is not None and type(b) not in (torch.Tensor, torch.nn.Parameter):
            return False
        if w.dim() != 2 or x.dim() < 2 or x.shape[-1] != w.shape[1] or not w.is_floating_point():
            return False
        if x.dtype != w.dtype or x.device != w.device:
            return False
        if b is not None and (b.dtype != w.dtype or b.device != w.device):
            return False
        if torch.is_grad_enabled() and (w.requires_grad or x.requires_grad or (b is not None and b.requires_grad)):
            return False  # training: do not cache tensors that carry a graph
        return True

    def linear(self, module, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        e = self.entry(module)
        if e.disabled or not self.supported(x, w, b):
            return F.linear(x, w, b)
        key = weight_key(w)
        if e.filled() and e.matches(w, key):
            e.misses = 0
            e.hits += 1
        else:
            if e.filled():
                e.misses += 1
                if e.misses >= MISSES_TO_DISABLE:
                    e.drop()
                    e.disabled = True
                    if not e.warned:
                        e.warned = True
                        log.warning("gfx12 linear fix: the weight of '%s' changes on every call (LoRA applied on "
                                    "the fly, or a per-call cast?); this layer goes back to F.linear.", e.name)
                    return F.linear(x, w, b)
            if not e.buffer_fits(w) and self.reserve_only:
                e.unreserved_calls += 1
                return F.linear(x, w, b)
            self._build(e, w, key)
        k, n = w.shape[1], w.shape[0]
        x2 = x.reshape(-1, k)
        out = torch.mm(x2, e.wt) if b is None else torch.addmm(b, x2, e.wt)
        return out.reshape(*x.shape[:-1], n)

    def _build(self, e: Entry, w, key):
        if w.is_cuda:
            torch.cuda.synchronize(w.device)
        e.wt = self.transpose(w, out=e.wt) if e.buffer_fits(w) else self.transpose(w)
        if w.is_cuda:
            torch.cuda.synchronize(w.device)
        e.ref = weakref.ref(w)
        e.key = key
        e.builds += 1
        self.total_builds += 1
        log.debug("gfx12 linear fix: built W.T for %s", e.name)


class Adapter:
    """How to get the effective weight of a Linear. The ComfyUI one is in nodes.py.

    - run_every_op(): what the original Linear.forward runs first (ComfyUI uses it for interrupts).
    - uses_cast(m): True if the original forward would take the cast path.
    - cast_context(m, x): context manager that yields the effective (weight, bias).
    """

    def run_every_op(self):
        pass

    def uses_cast(self, module) -> bool:
        return False

    def cast_context(self, module, x) -> ContextManager:
        raise NotImplementedError


PATCH_MARK = "__gfx12_linear_fix__"


def make_forward(module, cache: Cache, adapter: Adapter):
    """forward(input) to install as an instance attribute of the Linear."""

    def forward(input, *args, **kwargs):
        if args or kwargs:  # not the plain Linear.forward(input) signature
            return type(module).forward(module, input, *args, **kwargs)
        adapter.run_every_op()
        if adapter.uses_cast(module):
            # The matmul must run inside the context so the weight's use is visible to offload streams.
            with adapter.cast_context(module, input) as (weight, bias):
                return cache.linear(module, input, weight, bias)
        return cache.linear(module, input, module.weight, module.bias)

    setattr(forward, PATCH_MARK, True)
    return forward


def select_layers(model: torch.nn.Module, is_comfy_linear: Callable[[torch.nn.Module], bool]):
    """[(name, module)] for every Linear whose in_features is a multiple of 4096.
    Linears with their own forward (quantized ops, for example) are skipped."""
    chosen, skipped = [], []
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear) or m.in_features % STRIDE_MULTIPLE != 0:
            continue
        (chosen if is_comfy_linear(m) else skipped).append((name, m))
    if skipped:
        log.info("gfx12 linear fix: %d layers skipped (not a standard ComfyUI Linear): %s",
                 len(skipped), ", ".join(n for n, _ in skipped[:5]))
    return chosen

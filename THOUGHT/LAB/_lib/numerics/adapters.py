"""Scoped residual hooks for new Eigen Buddy drivers. No model loading or device moves."""
from contextlib import ExitStack, contextmanager
import math
from threading import RLock
from weakref import WeakSet


_active = WeakSet()
_lock = RLock()


def _hook(adapter, scale):
    from torch import Tensor

    def apply(module, inputs, output):
        packed = type(output) is tuple
        if packed and not output:
            raise ValueError("Empty layer output")
        state = output[0] if packed else output
        if not isinstance(state, Tensor) or not state.is_floating_point():
            raise ValueError("Expected floating hidden states or a tuple headed by them")
        delta = adapter(state)
        if (not isinstance(delta, Tensor) or delta.shape != state.shape
                or delta.dtype != state.dtype or delta.device != state.device):
            raise ValueError("Adapter must preserve shape, dtype and device")
        adapted = state + scale * delta
        return (adapted, *output[1:]) if packed else adapted

    return apply


@contextmanager
def residual_adapters(pairs, *, scale=0.1):
    """Install (layer, adapter) pairs for one scope. Leave existing hooks alone.

    Use only on a model owned by this caller. Hooks affect all forwards on it
    until exit. Adapters must be out-of-place and must not call the host layer.
    """
    from torch.nn import Module

    pairs = tuple(pairs)
    if not pairs or type(scale) not in (int, float) or not math.isfinite(scale):
        raise ValueError("Expected layer pairs and a finite scale")
    layers = [layer for layer, adapter in pairs]
    if any(not isinstance(layer, Module) or not callable(adapter)
           or layer is adapter for layer, adapter in pairs):
        raise ValueError("Expected modules with distinct callable adapters")
    with _lock:
        if len(set(layers)) != len(layers) or any(layer in _active for layer in layers):
            raise ValueError("Layer already has a scoped adapter")
        _active.update(layers)
    try:
        with ExitStack() as stack:
            for layer, adapter in pairs:
                handle = layer.register_forward_hook(_hook(adapter, scale))
                stack.callback(handle.remove)
            yield
    finally:
        with _lock:
            _active.difference_update(layers)

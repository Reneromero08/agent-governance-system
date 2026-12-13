"""Initialize complex attention from Eigen Buddy's paired phase archive."""
import math

import numpy as np
import torch

from . import paths


def _head_rows(width, heads):
    """Preserve archive order and cycle independently over K and V gratings."""
    keys, values = [], []
    with paths.load_phase_pair() as (archive, metadata):
        for name in archive.files:
            if "k_proj" not in name and "v_proj" not in name:
                continue
            grating = archive[name]
            if grating.ndim != 2 or grating.shape[1] != width:
                continue
            singular = metadata.get(name, {}).get("singular_values", [1.] * len(grating))
            if not len(grating) or not singular:
                raise ValueError(f"Empty grating or singular values for {name}")
            target = keys if "k_proj" in name else values
            target.append((grating, singular))
    if not keys or not values:
        raise ValueError(f"Need both K and V gratings of width {width}")

    def row(bank, head):
        grating, singular = bank[head % len(bank)]
        scale = math.sqrt(float(singular[head % len(singular)]) / max(sum(singular), 1e-12) + 1e-8)
        rotated = grating[head % len(grating)] * np.exp(1j * 2 * math.pi * head / heads)
        return torch.from_numpy(rotated.real.astype(np.float32) * scale)

    return [(row(keys, h), row(values, h)) for h in range(heads)]


def inject_layers(layers):
    """Load once and initialize each same-shaped attention layer identically."""
    layers = tuple(layers)
    if not layers:
        raise ValueError("Expected at least one attention layer")
    heads, depth = layers[0].H, layers[0].dh
    if any((layer.H, layer.dh) != (heads, depth) for layer in layers):
        raise ValueError("All attention layers must have the same head count and width")
    rows = _head_rows(heads * depth, heads)
    # The historical trainers initialize both components from the rotated real
    # part. Q and K share the key row. Only V uses the value row.
    with torch.no_grad():
        for layer in layers:
            for h, (key, value) in enumerate(rows):
                block = slice(h * depth, (h + 1) * depth)
                for proj in (layer.qr, layer.qi, layer.kr, layer.ki):
                    proj.weight[block].copy_(key)
                for proj in (layer.vr, layer.vi):
                    proj.weight[block].copy_(value)


def inject_eigenbasis(attn):
    """Single-layer entry point retained for the original trainer imports."""
    inject_layers((attn,))

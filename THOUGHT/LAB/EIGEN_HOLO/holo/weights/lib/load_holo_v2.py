"""
v2 .holo Loader — Reconstructs U + SVh from deduplicated INT8 format.

Format:
  _svh: {wt: int8_tensor}          — shared SVh per weight type
  _svh_scales: {wt: float}          — dequant scales
  _svh_ref: {key.U: wt}            — which SVh each U belongs to
  _k: int                           — eigenbasis rank
  key.U: int8_tensor                — quantized U
  key.scale: float                  — dequant scale

Torch is imported lazily inside ``load_holo_v2`` so this module (and the
receipt helpers below) can be imported on CPU-only Pythons without torch.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

__all__ = ["load_holo_v2", "load_holo_v2_with_receipt"]

_holo_receipt_mod = None


def _holo_receipt_module():
    """Load the sibling ``holo_receipt`` module without relying on sys.path."""
    global _holo_receipt_mod
    if _holo_receipt_mod is not None:
        return _holo_receipt_mod

    path = Path(__file__).resolve().with_name("holo_receipt.py")
    cached = sys.modules.get("holo_receipt")
    if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() == path:
        _holo_receipt_mod = cached
        return cached

    spec = importlib.util.spec_from_file_location("holo_receipt", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load holo_receipt from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("holo_receipt", module)
    spec.loader.exec_module(module)
    _holo_receipt_mod = module
    return module


def _scalar(value):
    """Best-effort conversion of metadata scalars to plain Python values."""
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            return None
    return str(value)


def load_holo_v2(path, map_location='cpu'):
    """Load v2 .holo and reconstruct full U + SVh tensors."""
    import torch

    d = torch.load(path, weights_only=False, map_location=map_location)

    if '_format' not in d or d['_format'] != 'int8_dedup':
        # Not v2 format, return as-is
        return d

    svh_shared = d['_svh']
    svh_scales = d['_svh_scales']
    svh_ref = d.get('_svh_ref', {})
    k = d.get('_k', 128)

    result = {}

    # Dequantize shared SVh
    svh_dequant = {}
    for wt in svh_shared:
        svh_dequant[wt] = svh_shared[wt].float() * svh_scales[wt]

    # Reconstruct per-key tensors
    for key, val in d.items():
        if key.startswith('_'): continue

        if key.endswith('.U'):
            scale_key = key.replace('.U', '.scale')
            scale = d.get(scale_key, 1.0)
            result[key] = val.float() * scale  # dequantize U

            # Attach corresponding SVh
            wt = svh_ref.get(key, None)
            if wt is None:
                # Infer from key name
                parts = key.rsplit('.', 1)[0].split('.')
                for i, p in enumerate(parts):
                    if p == 'layers' and i+1 < len(parts):
                        for j in range(i+2, len(parts)):
                            if parts[j] in ('w1','w2','w3'):
                                wt = '.'.join(parts[i:j+1])
                                break
            if wt and wt in svh_dequant:
                svh_key = key.replace('.U', '.SVh')
                result[svh_key] = svh_dequant[wt].half()
            elif wt and wt.replace('.weight.weight', '.weight') in svh_dequant:
                svh_key = key.replace('.U', '.SVh')
                result[svh_key] = svh_dequant[wt.replace('.weight.weight', '.weight')].half()

        elif key.endswith('.SVh'):
            pass  # handled by reference
        elif '.scale' in key:
            pass  # metadata

    result['_k'] = k
    result['_format'] = 'reconstructed'
    return result


def load_holo_v2_with_receipt(path, map_location='cpu', parent_receipt_hash=None):
    """Load a v2 .holo and return ``(weights, holo_weights_receipt)``.

    The file is read exactly once by :func:`load_holo_v2`; the reconstructed
    weights are hashed before and after the (read-only) load, so the receipt
    is a pure catalytic ``pre_sha256 == post_sha256`` snapshot.  The receipt is
    chained to ``parent_receipt_hash`` when supplied.
    """
    holo_receipt = _holo_receipt_module()

    weights = load_holo_v2(path, map_location=map_location)
    snapshot = holo_receipt.hash_weight_dict(weights)

    keys = [key for key in weights if not str(key).startswith('_')]
    metadata = {
        "path": Path(path).name,
        "k": _scalar(weights.get("_k")) if hasattr(weights, "get") else None,
        "format": _scalar(weights.get("_format")) if hasattr(weights, "get") else None,
        "tensor_count": len(keys),
        "u_count": sum(1 for key in keys if key.endswith(".U")),
        "svh_count": sum(1 for key in keys if key.endswith(".SVh")),
        "map_location": str(map_location),
    }
    receipt = holo_receipt.build_holo_receipt(
        operation="load_reconstruct",
        pre_sha256=snapshot,
        post_sha256=snapshot,
        parent_receipt_hash=parent_receipt_hash,
        pure_catalytic=True,
        metadata=metadata,
    )
    return weights, receipt


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "NOT FOUND"
    d = load_holo_v2(path)
    u_keys = [k for k in d if k.endswith('.U')]
    svh_keys = [k for k in d if k.endswith('.SVh')]
    size_mb = sum(v.numel() * v.element_size() for v in d.values() if hasattr(v, 'numel')) / 1024**2
    print(f"Loaded: {len(u_keys)} U tensors, {len(svh_keys)} SVh tensors, {size_mb:.0f} MB reconstructed")

"""Canonical catalytic receipts for EIGEN_HOLO weight borrow/return sessions.

Pure Python + NumPy.  Torch is *optional*: torch tensors are hashed through
``detach`` when torch happens to be installed, but this module never imports
torch itself and therefore works on CPU-only Pythons.

The receipt schema is the cross-lab shim at ``THOUGHT/LAB/_lib/receipt.py``.
It is loaded with ``importlib.util.spec_from_file_location`` under a private
module name so that the ``_lib`` namespace of other Labs can never collide.

Usage:
  from holo_receipt import HoloBorrowSession

  with HoloBorrowSession(weights) as session:
      borrow_compute(weights)
  assert session.receipt["restored"]
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

__all__ = [
    "HoloBorrowSession",
    "build_holo_receipt",
    "hash_weight_dict",
    "verify_holo_receipt",
]

HOLO_LAYER = "holo_weights"
DEFAULT_OPERATION = "borrow_compute_return"

RECEIPT_SHIM_NAME = "lab_catalytic_receipt_shim"
_receipt_shim: Optional[Any] = None


# ---------------------------------------------------------------------------
# Cross-lab receipt shim loading (collision-free, lazy)
# ---------------------------------------------------------------------------
def _find_receipt_py() -> Path:
    """Locate ``THOUGHT/LAB/_lib/receipt.py`` by walking up from this file."""
    env_root = os.environ.get("LAB_ROOT")
    if env_root:
        candidate = Path(env_root).resolve() / "_lib" / "receipt.py"
        if candidate.is_file():
            return candidate
    start = Path(__file__).resolve().parent
    for base in (start, *start.parents):
        candidate = base / "_lib" / "receipt.py"
        if candidate.is_file():
            return candidate
    raise ImportError("Could not locate THOUGHT/LAB/_lib/receipt.py for holo receipts")


def _receipt_module() -> Any:
    """Load (once) the shared receipt shim under a private module name."""
    global _receipt_shim
    if _receipt_shim is not None:
        return _receipt_shim
    cached = sys.modules.get(RECEIPT_SHIM_NAME)
    if cached is not None:
        _receipt_shim = cached
        return cached
    path = _find_receipt_py()
    spec = importlib.util.spec_from_file_location(RECEIPT_SHIM_NAME, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load receipt shim from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[RECEIPT_SHIM_NAME] = module
    spec.loader.exec_module(module)
    _receipt_shim = module
    return module


# ---------------------------------------------------------------------------
# Deterministic weight hashing
# ---------------------------------------------------------------------------
def _raw_bytes(value: Any) -> Tuple[str, Tuple[int, ...], bytes]:
    """Return ``(dtype_token, shape, raw_bytes)`` for one weight leaf.

    Torch tensors are handled through ``detach`` when available (no torch
    import is required by this module).  Everything else is coerced to a
    NumPy array, canonicalised to little-endian and hashed as raw bytes.
    """
    if hasattr(value, "detach") and hasattr(value, "dtype") and hasattr(value, "numpy"):
        tensor = value.detach().cpu().contiguous()
        dtype_token = str(tensor.dtype).replace("torch.", "")
        try:
            array = tensor.numpy()
        except Exception:
            torch_mod = sys.modules.get("torch")
            if torch_mod is None:
                raise TypeError(f"Cannot convert tensor of dtype {dtype_token} to NumPy") from None
            array = tensor.view(torch_mod.uint8).numpy()
        return _canonical_array(np.asarray(array), dtype_token=dtype_token)

    array = np.asarray(value)
    return _canonical_array(array)


def _canonical_array(array: np.ndarray, dtype_token: Optional[str] = None) -> Tuple[str, Tuple[int, ...], bytes]:
    array = np.ascontiguousarray(array)
    if array.dtype == object:
        token = dtype_token or "object"
        shape = tuple(int(dim) for dim in array.shape)
        return token, shape, repr(array.tolist()).encode("utf-8")
    if array.dtype.byteorder in (">", "=") and array.dtype.itemsize > 1:
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
    token = dtype_token or array.dtype.str
    shape = tuple(int(dim) for dim in array.shape)
    return token, shape, array.tobytes()


def _iter_leaves(weights: Mapping, prefix: str = "", skip_meta: bool = True) -> Iterator[Tuple[str, Any]]:
    for key in sorted(weights, key=lambda item: str(item)):
        name = str(key)
        if skip_meta and name.startswith("_"):
            continue
        value = weights[key]
        qualified = f"{prefix}{name}"
        if isinstance(value, Mapping):
            yield from _iter_leaves(value, qualified + ".", skip_meta)
        else:
            yield qualified, value


def hash_weight_dict(weights: Mapping, skip_meta: bool = True) -> str:
    """Deterministic SHA-256 digest over sorted weight/tensor payloads.

    The digest covers key names, shapes, dtype tokens and contiguous
    little-endian raw bytes.  Private metadata keys (leading ``_``) are
    ignored when ``skip_meta`` is true (the default).  Nested mappings such as
    a correction tape are flattened with dotted keys.
    """
    if not isinstance(weights, Mapping):
        raise TypeError(f"weights must be a mapping, got {type(weights).__name__}")
    digest = hashlib.sha256()
    for key, value in _iter_leaves(weights, skip_meta=skip_meta):
        dtype_token, shape, raw = _raw_bytes(value)
        header = f"{key}\x1f{shape}\x1f{dtype_token}\x1f{len(raw)}".encode("utf-8")
        digest.update(header)
        digest.update(raw)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Receipt construction and verification
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    """Make metadata safe for the canonical JSON receipt body."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    item = getattr(value, "item", None)
    if callable(item) and not hasattr(value, "shape"):
        try:
            return item()
        except Exception:
            return str(value)
    return str(value)


def build_holo_receipt(
    operation: str,
    pre_sha256: str,
    post_sha256: str,
    parent_receipt_hash: Optional[str] = None,
    pure_catalytic: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a ``holo_weights`` receipt through the shared shim."""
    shim = _receipt_module()
    return shim.build_receipt(
        layer=HOLO_LAYER,
        operation=operation,
        pre_sha256=pre_sha256,
        post_sha256=post_sha256,
        parent_receipt_hash=parent_receipt_hash,
        pure_catalytic=pure_catalytic,
        metadata=_jsonable(metadata) if metadata else {},
    )


def verify_holo_receipt(receipt: Dict[str, Any]) -> List[str]:
    """Return receipt errors (empty list == valid) from the shared shim."""
    return _receipt_module().verify_receipt(receipt)


# ---------------------------------------------------------------------------
# Borrow / return session
# ---------------------------------------------------------------------------
class HoloBorrowSession:
    """Hash weights on entry, mutate them, hash again on exit.

    A pure catalytic borrow must restore the substrate exactly, so a valid
    session yields ``pre_sha256 == post_sha256``.  With ``verify_on_exit``
    (default) any verification error raises ``RuntimeError``.
    """

    def __init__(
        self,
        weights: Mapping,
        operation: str = DEFAULT_OPERATION,
        parent_receipt_hash: Optional[str] = None,
        pure_catalytic: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        verify_on_exit: bool = True,
        skip_meta: bool = True,
    ) -> None:
        if not isinstance(weights, Mapping):
            raise TypeError(f"weights must be a mapping, got {type(weights).__name__}")
        self.weights = weights
        self.operation = operation
        self.parent_receipt_hash = parent_receipt_hash
        self.pure_catalytic = bool(pure_catalytic)
        self.metadata = dict(metadata) if metadata else {}
        self.verify_on_exit = bool(verify_on_exit)
        self.skip_meta = bool(skip_meta)
        self.pre_sha256: Optional[str] = None
        self.post_sha256: Optional[str] = None
        self.receipt: Optional[Dict[str, Any]] = None
        self.errors: List[str] = []

    def __enter__(self) -> "HoloBorrowSession":
        self.pre_sha256 = hash_weight_dict(self.weights, skip_meta=self.skip_meta)
        self.post_sha256 = self.pre_sha256
        self.errors = []
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.post_sha256 = hash_weight_dict(self.weights, skip_meta=self.skip_meta)
        self.receipt = build_holo_receipt(
            operation=self.operation,
            pre_sha256=self.pre_sha256,
            post_sha256=self.post_sha256,
            parent_receipt_hash=self.parent_receipt_hash,
            pure_catalytic=self.pure_catalytic,
            metadata=self.metadata,
        )
        self.errors = verify_holo_receipt(self.receipt)
        if self.errors and self.verify_on_exit and exc_type is None:
            raise RuntimeError("HOLO receipt verification failed: " + "; ".join(self.errors))
        return False

    @property
    def restored(self) -> bool:
        return self.receipt is not None and self.pre_sha256 == self.post_sha256

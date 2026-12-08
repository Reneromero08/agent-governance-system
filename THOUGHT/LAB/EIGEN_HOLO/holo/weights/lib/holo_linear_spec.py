"""Canonical HoloLinear factor-orientation specification and NumPy reference.

All .holo low-rank weight factors follow one orientation convention:
  W ~= U @ SVh
  U:   shape (out_features, k)
  SVh: shape (k, in_features)
  x:   shape (..., in_features)
  y:   x @ W.T = (x @ SVh.T) @ U.T + bias   -> shape (..., out_features)
"""
from __future__ import annotations

import numpy as np

HOLO_LINEAR_CONVENTION = "U(out,k), SVh(k,in), forward = x @ SVh.T @ U.T"


def holo_linear_numpy(
    x: np.ndarray,
    U: np.ndarray,
    SVh: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Reference NumPy forward pass enforcing canonical HoloLinear shapes."""
    x_arr = np.asarray(x)
    u_arr = np.asarray(U)
    svh_arr = np.asarray(SVh)
    if u_arr.ndim != 2 or svh_arr.ndim != 2:
        raise ValueError(f"U and SVh must be 2D, got U={u_arr.shape}, SVh={svh_arr.shape}")
    if u_arr.shape[1] != svh_arr.shape[0]:
        raise ValueError(f"Inner rank mismatch: U={u_arr.shape}, SVh={svh_arr.shape}")
    if x_arr.shape[-1] != svh_arr.shape[1]:
        raise ValueError(
            f"Input dim mismatch: x.shape[-1]={x_arr.shape[-1]} != SVh.shape[1]={svh_arr.shape[1]}"
        )
    out = (x_arr @ svh_arr.T) @ u_arr.T
    if bias is not None:
        out = out + np.asarray(bias)
    return out

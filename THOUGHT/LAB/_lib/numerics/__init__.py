"""Reusable numeric conventions for new Compass, NEO and Eigen experiments.

NumPy and torch are optional until a caller requests their corresponding routine.
"""
import io
import math
import statistics

from _lib.modular_rank import rank_mod
from _lib.receipt import sha256_bytes

Q16 = 65536.0


def sample_q16(n, dim, rng, device, scale=4.0):
    """Draw real samples in the supplied NumPy stream, round on CPU, then transfer."""
    import numpy as np
    import torch

    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


def weights_bytes_and_sha256(model):
    """Hash exactly the torch.save state_dict bytes. Preserve key order and storage sharing."""
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    data = buf.getvalue()
    return data, sha256_bytes(data)


def gf2_rank(matrix):
    """Rank of a dense integer matrix after reduction mod 2, without mutating input."""
    return rank_mod(matrix, 2)


def gf2_det(matrix):
    """For a square matrix over GF(2) the only nonzero determinant is one."""
    import numpy as np

    a = np.asarray(matrix) if isinstance(matrix, np.ndarray) else np.asarray(matrix, dtype=object)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Expected a square matrix")
    return int(gf2_rank(a) == a.shape[0])


def det_bitsliced(rows):
    """Determinants of 64 binary matrices per word. One int64 vector per cell.

    The bit at position k in each cell belongs to matrix k. Work on clones
    on the caller's device. Never select a GPU or change the default device.
    """
    import torch

    m = len(rows)
    if not m or any(len(row) != m for row in rows):
        raise ValueError("Expected a nonempty square of word vectors")
    first = rows[0][0]
    if any(not isinstance(cell, torch.Tensor) or cell.ndim != 1 or cell.dtype != torch.int64
           or cell.device != first.device or cell.shape != first.shape
           for row in rows for cell in row):
        raise ValueError("Expected matching int64 vectors on a single device")
    a = [[cell.clone() for cell in row] for row in rows]
    alive = torch.full_like(first, -1)
    for c in range(m):
        for r in range(c + 1, m):
            need = (~a[c][c]) & a[r][c]
            for j in range(c, m):
                diff = (a[c][j] ^ a[r][j]) & need
                a[c][j] ^= diff
                a[r][j] ^= diff
        alive &= a[c][c]
        for r in range(c + 1, m):
            for j in range(c + 1, m):
                a[r][j] ^= a[r][c] & a[c][j]
    return alive


def timing_summary_ms(samples):
    """Wave 75 order statistics, with no device timing or warm-up policy implied."""
    values = sorted(float(x) for x in samples)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected finite, nonnegative timings")
    n = len(values)
    spread = values[(3 * n) // 4] - values[n // 4]
    return dict(median_ms=round(statistics.median(values), 3), iqr_ms=round(spread, 3),
                min_ms=round(values[0], 3))

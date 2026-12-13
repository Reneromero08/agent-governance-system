"""Shared integer transforms and geometric comparisons of anonymous observations."""
import numpy as np


def walsh(values):
    """Unnormalized Walsh-Hadamard transform along the last axis, without wraparound."""
    x = np.asarray(values)
    if x.ndim == 0 or not x.shape[-1] or x.shape[-1] & (x.shape[-1]-1):
        raise ValueError("Expected a power of two")
    if x.dtype.kind not in "biu":
        raise TypeError("Expected integer observations")
    n = x.shape[-1]
    bound = max(abs(int(x.min(initial=0))), abs(int(x.max(initial=0)))) * n
    if bound > np.iinfo(np.int64).max:
        raise OverflowError("Walsh sum may exceed int64")
    out = np.array(x, dtype=np.int64, copy=True, order="C")
    width = 1
    while width < n:
        blocks = out.reshape(-1, 2, width)
        a, b = blocks[:, 0].copy(), blocks[:, 1].copy()
        blocks[:, 0], blocks[:, 1] = a+b, a-b
        width *= 2
    return out


def anonymous_scores(letters):
    """Upper triangle of overlaps between normalized equal-symbol projectors.

    Rows are observers, columns are the same objects across observers.
    Each observer may independently rename its symbols.
    """
    x = np.asarray(letters)
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("Expected a nonempty matrix of symbols")
    groups = x[:, :, None] == x[:, None, :]
    sizes = groups.sum(axis=2, keepdims=True)
    if not sizes.all():
        raise ValueError("Symbols must compare equal to themselves")
    projectors = (groups / sizes).reshape(len(x), -1)
    return (projectors @ projectors.T)[np.triu_indices(len(x), 1)]


def cyclic_correlation(values):
    """Integer lag sums through half a cycle, including zero lag."""
    x = np.asarray(values)
    if x.ndim != 2 or not x.shape[1] or x.dtype.kind not in "biu":
        raise ValueError("Expected rows of integer signals")
    n = x.shape[1]
    bound = max(abs(int(x.min(initial=0))), abs(int(x.max(initial=0))))
    if n * bound**2 > np.iinfo(np.int64).max:
        raise OverflowError("Cyclic correlation may exceed int64")
    x = x.astype(np.int64, copy=False)
    return np.stack([(x*np.roll(x, d, axis=1)).sum(1) for d in range(n//2+1)], axis=1)

"""Rotation, reflection and global sign invariants of eleven-site ternary words."""
import numpy as np


def _words(words):
    a = np.asarray(words)
    if (a.ndim != 2 or a.shape[1] != 11 or a.dtype.kind not in "iu"
            or not np.isin(a, (-1, 0, 1)).all()):
        raise ValueError("Expected rows of eleven entries from {-1, 0, 1}")
    return a.astype(np.int32, copy=False)


def autocorrelation(words):
    """Return the independent cyclic lags 0..5, including the active count."""
    a = _words(words)
    return np.stack([(a * np.roll(a, lag, axis=1)).sum(1) for lag in range(6)], axis=1)


def triple_energy(words, offsets=((1, 2), (1, 3), (1, 5), (2, 5))):
    """Paired triple correlations, invariant under both reflection and negation.

    Form each third moment on a single word before squaring and combining
    reflected offsets. Averaging opposite words beforehand erases the signal.
    """
    a = _words(words)

    def moment(i, j):
        return (a * np.roll(a, -i, axis=1) * np.roll(a, -j, axis=1)).sum(1)

    return np.stack([moment(i, j)**2 + moment(-i, -j)**2 for i, j in offsets], axis=1)


def signatures(words):
    """Pairwise and third-order descriptors in a fixed, batch-independent order."""
    return np.column_stack((autocorrelation(words), triple_energy(words)))

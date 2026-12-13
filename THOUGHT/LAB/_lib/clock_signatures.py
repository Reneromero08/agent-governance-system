"""Rotation, reflection and global sign invariants of eleven-site ternary words."""
from operator import index

import numpy as np

from .invariants import cyclic_correlation


def _words(words):
    a = np.asarray(words)
    if (a.ndim != 2 or a.shape[1] != 11 or a.dtype.kind not in "iu"
            or not np.isin(a, (-1, 0, 1)).all()):
        raise ValueError("Expected rows of eleven entries from {-1, 0, 1}")
    return a.astype(np.int32, copy=False)


def autocorrelation(words):
    """Return the independent cyclic lags 0..5, including the active count."""
    return cyclic_correlation(_words(words))


def fourth_correlation(words):
    """Signed fourth moment, symmetrized over offsets (0, 0, 1, 3) and its mirror."""
    a = _words(words)
    forward = np.roll(a, -1, axis=1) * np.roll(a, -3, axis=1)
    backward = np.roll(a, 1, axis=1) * np.roll(a, 3, axis=1)
    return (a**2 * (forward + backward)).sum(1)


def sparse_signatures(words):
    """Complete only for the balanced three-plus, three-minus clock alphabet."""
    a = _words(words)
    if any(np.any((a == s).sum(1) != 3) for s in (-1, 1)):
        raise ValueError("Expected three positive and three negative sites")
    return np.column_stack((autocorrelation(a), fourth_correlation(a)))


def claim_loss(representatives):
    """Degree-four loss, rows for claims and columns for true shapes.

    Pass the full dense or sparse codebook with one row per shape. At equal
    autocorrelation, orient the fourth moment toward the sole alternative.
    Verify strict positivity off the diagonal on the supplied domain.
    """
    c = autocorrelation(representatives)
    d = fourth_correlation(representatives)
    distance = ((c[:, None] - c[None, :])**2).sum(2)
    delta = d[None, :] - d[:, None]
    tied = distance == 0
    direction = np.sign((tied*delta).sum(1))
    loss = 2*distance + direction[:, None]*delta
    if (not len(c) or np.any(tied.sum(1) > 2)
            or np.any(loss[~np.eye(len(c), dtype=bool)] <= 0)):
        raise ValueError("No strict fourth-order certificate for this codebook")
    return loss


def moment_gram(words, order):
    """44 times the Gram matrix of orbit means of (1, x) tensor powers.

    Supply one representative per class. Averaging the second factor over
    the group suffices because the dot product is invariant. Repeated group
    images correctly weight orbits with symmetries.
    """
    x = _words(words).astype(np.int64)
    h = index(order)
    if h < 0 or h > 15:  # 44 * 12**15 fits in int64
        raise ValueError("Expected moment order from 0 to 15")
    gram = np.zeros((len(x), len(x)), dtype=np.int64)
    for y in (x, x[:, ::-1]):
        for j in range(11):
            z = x @ np.roll(y, j, axis=1).T
            gram += (1+z)**h + (1-z)**h
    return gram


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

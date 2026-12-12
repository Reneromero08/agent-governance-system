"""Evaluator-side face generation for paired Compass panels.

FRAME: calibration. Keep these rows private until forecasts have been issued.
"""
from functools import reduce
from operator import xor

import numpy as np

from .compass_beliefs import SITES, translations


def plan(stream):
    draw = np.random.default_rng(810_000_000 + stream)
    a = int(draw.integers(96))
    b = int(draw.choice([h for h in range(96) if h // 32 != a // 32]))
    return dict(a=a, b=b, start=int(draw.integers(32, 40)), back=int(draw.integers(60, 68)))


def faces(s, i):
    """Preserve the draw order, including the loose control for older panels."""
    draw = np.random.default_rng(820_000_000 + 1000 * s + i)

    def word():
        return sum(1 << int(j) for j in draw.choice(16, size=8, replace=False))

    q = int(draw.integers(16))
    while True:
        words = [word() for _ in range(3)]
        signatures = {reduce(xor, (j for j in SITES if w >> j & 1)) for w in words}
        if len(signatures) != 3 or 0 in signatures:
            continue
        public = sum(w << (16 * j) for j, w in enumerate(words))
        library = translations(public)
        if len(set(library)) == 96:
            return public, library, q, word(), draw


def strata(reference):
    return [[j for j in SITES if reference >> j & 1 == bit] for bit in (0, 1)]


def permute(reference, word, draw):
    """Move sites within each reference sign and carry the second face with them."""
    mapping = list(SITES)
    if draw is not None:
        for group in strata(reference):
            for src, dst in zip(group, draw.permutation(group).tolist(), strict=True):
                mapping[src] = dst
    twin = sum(1 << mapping[j] for j in SITES if word >> j & 1)
    if sorted(mapping) != list(SITES) or any(
            (reference >> j & 1, word >> j & 1) != (reference >> k & 1, twin >> k & 1)
            for j, k in enumerate(mapping)):
        raise ValueError("Invalid sign-preserving mapping")
    return twin, mapping


def mapped_row(s, i, initial, zero, one):
    """Online Map and Adaptive Memory share the same measured worlds."""
    public, library, _, _, _ = faces(s, i)
    spec = plan(s)
    a = library[spec["a"]]
    b = a if i < 16 else library[spec["b"]]
    key = 1000 * s + i
    draw = None if i < 16 else np.random.default_rng(2_200_000_000 + key)
    twin, mapping = permute(a, b, draw)
    q = int(np.random.default_rng(2_300_000_000 + key).integers(16))
    return dict(s=s, i=i, public=public, zero=zero, truth=(b, twin), q=q, mapped=mapping[q])

"""Simulate a fresh masked pair with separate secret names on each reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
import numpy as np

from stride_source import CHUNK
from private_panel import subset

TYPES = ("Turn", "Flip", "Stride", "Shuffle", "Free")


def hidden(panel, slot):
    rng = np.random.default_rng([792370, panel, slot])
    order = np.random.default_rng([792371, panel]).permutation(len(TYPES))
    return TYPES[order[slot]], rng.permutation(11), rng.permutation(11)


def images(kind, rng, n):
    base = np.broadcast_to(np.arange(11), (n, 11))
    if kind == "Shuffle":
        return rng.permuted(base, axis=1)
    if kind == "Free":
        return base
    shift = rng.integers(11, size=(n, 1))
    if kind == "Turn":
        step = 1
    elif kind == "Flip":
        step = 1-2*rng.integers(2, size=(n, 1))
    elif kind == "Stride":
        step = rng.integers(1, 11, size=(n, 1))
    else:
        raise ValueError("Bad source")
    return (shift+base*step) % 11


def experiment(panel, slot, chunk):
    kind, left, right = hidden(panel, slot)
    rng = np.random.default_rng([792372, panel, slot, chunk])
    word = subset(rng, 8, CHUNK).T
    if kind == "Free":
        y = subset(rng, 8, CHUNK).T[:, :11]
    else:
        same = rng.integers(2, size=(CHUNK, 1))
        y = np.where(same, word[:, :11], word[:, 11:])
    raw = np.empty((CHUNK, 2, 11), dtype=np.uint8)
    raw[:, 0, left] = word[:, :11]
    pos = right[images(kind, rng, CHUNK)]
    raw[np.arange(CHUNK)[:, None], 1, pos] = y
    sensor = rng.integers(67, size=(*raw.shape, 12), dtype=np.uint8)
    return (sensor < (2+28*raw[..., None])).astype(np.uint8)

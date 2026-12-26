"""Discrete observer. Learn a Boolean instrument from repeated anonymous bytes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


PARITY = np.array([i.bit_count() % 2 for i in range(256)], dtype=np.uint8)


def basis(examples):
    differences = np.unique(examples[..., 0] ^ examples[..., 1])
    span, chosen = {0}, []
    for check in range(1, 256):
        if check in span or PARITY[differences & check].any():
            continue
        chosen.append(check)
        span |= {code ^ check for code in span}
    return tuple(chosen)


def project(values, checks):
    out = np.zeros_like(values, dtype=np.uint8)
    for i, check in enumerate(checks):
        out |= PARITY[values & check] << i
    return out


def features(values, width, products):
    bits = [(values >> j) & 1 for j in range(width)]
    columns = bits + ([a & b for a, b in combinations(bits, 2)] if products else [])
    return np.column_stack(columns).astype(np.uint16)


@dataclass(frozen=True)
class Circuit:
    checks: tuple
    products: bool
    coefficients: int
    ties: int

    def read(self, values):
        stable = project(values, self.checks)
        columns = features(stable.ravel(), len(self.checks), self.products)
        params = (self.coefficients >> np.arange(columns.shape[1])) & 1
        return ((columns @ params) % 2).reshape(values.shape)


def fit(examples, products):
    checks = basis(examples)
    codes = project(examples[..., 0], checks)
    alphabet, inverse = np.unique(codes.ravel(), return_inverse=True)
    pair_index = inverse.reshape(-1, 2)
    k = len(alphabet)
    counts = np.bincount(pair_index[:, 0]*k + pair_index[:, 1], minlength=k*k)
    columns = features(alphabet, len(checks), products)
    width = columns.shape[1]
    if width > 15:
        raise ValueError("Insufficient repeat diversity for enumeration")
    labels = np.arange(1, 1 << width, dtype=np.uint16)
    params = (labels[:, None] >> np.arange(width)) & 1
    values = (params @ columns.T) % 2
    legal = 2*values.sum(axis=1) == k
    if not legal.any():
        raise ValueError("No balanced circuit")
    values = values[legal]
    changes = values[:, :, None] ^ values[:, None, :]
    losses = changes.reshape(-1, k*k) @ counts
    winners = labels[legal][losses == losses.min()]
    return Circuit(checks, products, int(winners[0]), len(winners))

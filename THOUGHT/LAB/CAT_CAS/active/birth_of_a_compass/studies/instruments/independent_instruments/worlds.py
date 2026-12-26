"""Latent reversible transitions and two independent catalytic sensor calibrations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "blind_geometry"))
from world import Tape, check as require, paired


STATES = tuple(range(16))
RATES = (.04, .15, .27, .40)
TIED = (.16,)*4


def linear_map(rng, population, rows):
    while True:
        masks = rng.choice(population, size=rows, replace=False).tolist()
        output = [sum(((x & m).bit_count() % 2) << j for j, m in enumerate(masks))
                  for x in range(1 << rows)]
        if len(set(output)) == len(output):
            return np.array(output, dtype=np.uint8)


def coordinates(seed, degree):
    odds = [m for m in STATES if m.bit_count() % 2]
    z = linear_map(np.random.default_rng(seed), odds, 4)
    a, b, c, d = [(z >> j) & 1 for j in range(4)]
    if degree == 2:
        z = z ^ (15*((a ^ b) & (c ^ d)))
    elif degree == 3:
        z = z ^ (15*((a ^ b) & (a ^ c) & (a ^ d)))
    require(set(z) == set(STATES) and np.all(z[::-1] == (z ^ 15)), "Invalid coordinates")
    return z


def exchange(z):
    inverse = np.argsort(z)
    y = (z & 12) | ((z & 1) << 1) | ((z & 2) >> 1)
    return inverse[y]


def sample(seed, z, rates, n=4096):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 16, n)
    toggles = rng.random((n, 4)) < rates
    move = toggles @ np.array([1, 2, 4, 8])
    y = np.argsort(z)[z[x] ^ move]
    return np.column_stack((x, y))


def loans(seed, n=4096):
    rng = np.random.default_rng(seed)
    options = np.array([0, 1, 2, 4, 8]) ^ rng.integers(16)
    first = rng.integers(5, size=(n, 2))
    second = (first + rng.integers(1, 5, size=first.shape)) % 5
    return options[np.stack((first, second), axis=2)]


def spectra(pairs, other, rename):
    def counts(rows):
        mat = np.bincount(16*rows[:, 0]+rows[:, 1], minlength=256).reshape(16, 16)
        return mat + mat.T
    left, right = counts(pairs), counts(other)
    require(np.array_equal(right[np.ix_(rename, rename)], left), "Not a permutation")
    require(np.allclose(np.linalg.eigvalsh(left), np.linalg.eigvalsh(right),
                        atol=1e-8, rtol=0), "Spectrum changed")
    return sha256(left.tobytes()).hexdigest()


def physical(seed):
    """Exhaust the finite sensor table once. Only selected views enter fitting."""
    ra = np.random.default_rng(seed+1)
    rb = np.random.default_rng(seed+2)
    masks = [i for i in range(256) if (i >> 4) and (i & 15)]
    binary = linear_map(ra, masks, 8) ^ ra.integers(256, dtype=np.uint8)
    mixing = rb.normal(size=(20, 20))
    while np.linalg.cond(mixing) > 100:
        mixing = rb.normal(size=(20, 20))
    # The four loan bits are phase cells, with 0 and 2 standing for 0 and pi.
    # Flip every phase, copy its disturbed value to the meter, read both
    # channels, then uncompute the meter and restore every initial phase.
    x, r = np.indices((16, 16))
    phase = (2*((r[:, :, None] >> np.arange(4)) & 1)).astype(np.uint8)
    meter = np.zeros_like(phase)
    snapshot = lambda: x.tobytes() + phase.tobytes() + meter.tobytes()
    start = snapshot()
    phase ^= 2
    meter ^= phase
    observed = meter >> 1
    disturbed = observed @ np.array([1, 2, 4, 8])
    require(np.all(disturbed == (r ^ 15)), "Loan not disturbed")
    a = binary[16*x+disturbed]
    features = np.concatenate((np.eye(16)[x], 1.-2.*observed), axis=2)
    b = features @ mixing
    meter ^= phase
    phase ^= 2
    require(start == snapshot(), "Sensor tape mismatch")
    require(np.all((np.bitwise_or.reduce(a ^ a[:, :1], axis=1)) == 255),
            "Stable raw tap")
    require(np.all(np.ptp(b, axis=1) > 1e-9), "Stable raw component")
    codes = sorted({paired(i, 4) for i in STATES})
    sensor = Tape(4, dict(zip(codes, ra.permutation(8).tolist(), strict=True)))
    tokens = tuple(sensor.read(i, STATES, "evaluation") for i in STATES)
    return a, b, tokens, dict(pre=sha256(start).hexdigest(), post=sha256(snapshot()).hexdigest(),
                              phase_rows=256, original=sensor.receipt())


def observe(channel, pairs, settings):
    return channel[pairs[:, :, None], settings]

"""Render the public waves and transfer samples with restored borrowed bytes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
from hashlib import sha256

import numpy as np
from scipy.special import roots_legendre

from inputs import require

U = np.linspace(0., 2.5, 257)


def scaled_bessel(x, r, order=256):
    """exp(theta*r)*K_(ir)(x), via the shifted integral for real x."""
    theta = 1.1
    grid, weights = roots_legendre(order)
    grid = (grid+1)*2.25
    x = np.asarray(x)[..., None]
    envelope = np.exp(-np.cos(theta)*x*np.cosh(grid))
    phase = r*grid - np.sin(theta)*x*np.sinh(grid)
    return (envelope*np.cos(phase)) @ (weights*2.25)


def profile(r, coeff, order=256, grid=U):
    y = np.exp(grid)
    n = 1 + np.arange(len(coeff))
    radial = 2*np.pi*y[:, None]*n
    function = y**1.5*(scaled_bessel(radial, r, order) @ (n*coeff))
    # Odd modular parity forces this boundary reading exactly to zero.
    require(abs(function[0]) < 1e-9*np.max(np.abs(function)), "Wave fails odd parity at u=0")
    function[0] = 0.0
    return function / np.max(np.abs(function))


def borrow(array, rng):
    """Toggle a dirty loan and use it twice so its initial values cancel."""
    payload = np.asarray(array, dtype="<f8").view(np.uint8).copy()
    start = rng.integers(0, 256, payload.shape, dtype=np.uint8)
    work = start.copy()
    read = np.zeros_like(work)
    read ^= work
    work ^= payload
    disturbed = np.count_nonzero(work != start)
    read ^= work
    work ^= payload
    require(np.array_equal(work, start), "Loan not restored")
    require(np.array_equal(read, payload), "Readout differs from payload")
    digest = lambda value: sha256(value.tobytes()).hexdigest()
    return read.view("<f8"), dict(before=digest(start), after=digest(work),
                                  readout=digest(read), changed=int(disturbed), bytes=int(work.size))

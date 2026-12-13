"""Locate a hidden state while eliminating a single unknown prime weight.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast198.py short --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from band198 import CEILING, COUNT, P, WIDTH, require
import forecast194 as original
from prime_observer import gamma_log
from reopen import search
from window import Dirichlet, grid


@contextmanager
def band():
    with patch.multiple(original, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT,
                        cached=lru_cache(maxsize=COUNT)(original.factors)):
        yield


class Sweep(original.Sweep):
    def __init__(self, spectrum, h):
        self.arm, self.radius = "moving", WIDTH
        line, kernel = grid(WIDTH, 8)
        require(h in (.01, .02) and len(spectrum) == len(line), "Trial grid")
        self.kernel = kernel if h == .02 else np.exp(-(line[:, None]-.5)*(.01*np.arange(-4, 5)))
        self.spectrum = spectrum
        self.calls = self.work = self.initial = 0
        self.smallest = np.inf


def column(x, spectrum):
    require(len(x) == 11 and P[11]**2 > 512, "Not an affine completion")
    line, _ = grid(WIDTH, 8)
    return Dirichlet(P, np.r_[x, 1.]).evaluate(line)-spectrum


def eliminate(a, b):
    d = b@b
    w = -float(a@b/d) if d > 0 else 0.
    return a+w*b, w


def refine(spectrum, r0, extra=None):
    """Use the unadjusted norm for both losses. Keep all inferred weights raw."""
    line, kernel = grid(WIDTH, 8)
    values = np.stack([spectrum] if extra is None else [spectrum, extra])
    values[:, [0, -1]] *= .5

    def trial(shift):
        r = float(r0+shift)
        factors = np.exp(gamma_log(line, r)-gamma_log(2.5, r).real)
        z = ((values*factors)@kernel).real
        residual = z+z[:, ::-1]
        a, weight = residual[0], None
        if extra is not None:
            a, weight = eliminate(a, residual[1])
        norm = z[0]@z[0]
        loss = float(np.linalg.norm(a)**2/norm) if norm > 0 else np.inf
        return loss, weight

    point = minimize_scalar(lambda s: trial(s)[0], method="bounded",
                            bounds=(-.01, .01), options={"xatol": 1e-12})
    loss, weight = trial(point.x)
    require(point.success and np.isfinite([point.x, loss, weight or 0.]).all(), "Local fit")
    return dict(r=float(r0+point.x), defect=loss, inferred=weight, evaluations=point.nfev+1,
                columns=len(values), edge=bool(abs(point.x) >= .00999999))


def locate(spectrum, h):
    run = Sweep(spectrum, h)
    r, loss = search(run, CEILING)
    return dict(global_r=r, loss=loss, spacing=h, cost=run.cost())

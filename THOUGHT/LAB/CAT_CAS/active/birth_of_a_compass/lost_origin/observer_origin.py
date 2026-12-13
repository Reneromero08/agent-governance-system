"""Use only paid pairs for the alarm and paid lap marks for the diagnosis.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from hashlib import sha256
from math import gcd, prod

import numpy as np

from origin_source import BLOCK, BUDGET, HORIZON, LIMIT, check, journal
from four_bits import BROKEN, BASE
from detector import SAME, DEN
from lap_law import INDEX, laws


def factors():
    for a, b in zip(BROKEN, SAME):
        x, y = a*DEN, b*BASE
        g = gcd(x, y)
        yield x//g, y//g


FACTORS = list(factors())


def trace(stream):
    # Receipts commit to exactly the consumed prefix.
    path, tape = sha256(), sha256()
    total = 0

    def take():
        nonlocal total
        obs, rec = next(stream)
        total += obs.nbytes
        path.update(obs.tobytes())
        tape.update(journal(rec))
        return obs

    def finish(answer, time):
        return dict(answer=answer, time=time, bits=total, path=path.hexdigest(),
                    tape=tape.hexdigest())
    return take, finish


def alarm(stream):
    take, finish = trace(stream)
    top, bottom = 0, 1
    for k in range(1, HORIZON+1):
        z = take()
        check(z.shape == (BLOCK, 2) and np.all(z < 2), "Monitor window")
        counts = np.bincount(2*z[:, 0]+z[:, 1], minlength=4).tolist()
        # R_k sums the likelihood ratios for the k active starts.
        top = (top+bottom)*prod(u**n for (u, _), n in zip(FACTORS, counts))
        bottom *= prod(v**n for (_, v), n in zip(FACTORS, counts))
        if top >= (HORIZON*(LIMIT-1)+k)*bottom:
            return finish("alarm", k)
        g = gcd(top, bottom)
        top, bottom = top//g, bottom//g
    return finish("quiet", HORIZON)


def verdict(observations):
    # Enclose the odds with outward rounding at 96 fractional bits.
    # Resolve any ambiguous comparison against the exact prefix products.
    unit = 1 << 96
    lo = hi = unit
    history = []
    for step, (a, b) in enumerate(observations, 1):
        history.append((a, b))
        lo, hi = lo*a//b, (hi*a+b-1)//b
        if lo >= LIMIT*unit:
            return "R", step
        if LIMIT*hi <= unit:
            return "I", step
        if hi >= LIMIT*unit or LIMIT*lo <= unit:
            x = prod(u for u, _ in history)
            y = prod(v for _, v in history)
            if x >= LIMIT*y:
                return "R", step
            if LIMIT*x <= y:
                return "I", step
            lo, hi = x*unit//y, (x*unit+y-1)//y
    return "?", len(history)


def diagnose(stream, r, t, shape, shuffles=None):
    take, finish = trace(stream)
    a, b, _ = laws(r, t, shape)
    powers = 1 << np.arange(11)

    def evidence():
        for k in range(BUDGET//r):
            z = take()
            check(z.shape == (2, 11, r) and np.all(z < 2), "Lap input")
            y = z.sum(axis=2) >= t
            if shuffles is not None:
                y[1] = y[1, shuffles[k]]
            i, j = INDEX[y @ powers] if shape else y.sum(axis=1)
            yield a[i, j], b[i, j]
    return finish(*verdict(evidence()))

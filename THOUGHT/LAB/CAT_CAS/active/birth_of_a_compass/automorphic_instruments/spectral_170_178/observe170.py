"""Fit prefixes, then freeze triple observations without predicting a fourth.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from band170 import (COUNT, HERE, PRIMES, STREAMS, load, pins, previous,
                     record, require, sources)
from transfer_policy import Reader, a
from strict_match import comparison

# The enlarged search still shares the old gamma table. Cache the
# complete quarter grid rather than evicting part of it every scan.
a.coarse_factors = lru_cache(maxsize=768)(a.coarse_factors.__wrapped__)
STEPS = (10, 11, 13, 16)
TEN, EXTRA = HERE/"ten.json", HERE/"extra.json"


def origin():
    return pins("band170.py", "observe170.py", "streams.json", "PROTOCOL.md",
                "../spectral_150_160/transfer_policy.py", "../spectral_140_150/calibrated.py",
                "../spectral_140_150/adaptive.py", "../prime_observer.py",
                "../hardening/instruments.py", "../hardening/strict_match.py")


def triple(job):
    j, prefix = job
    n = len(prefix)
    require(n in STEPS, "Wrong purchase")
    inst = Reader(prefix, np.random.default_rng([538083, j, n]), 180)
    x, y = inst.roots(6, 3), inst.roots(8, 3)
    require(inst.receipt["before"] == inst.receipt["after"] and
            inst.receipt["changed"] > 0, "Borrowed tape")
    return dict(n=n, fits=inst.fits, valid=inst.valid, six=x, eight=y,
                gap=comparison(x, y, 3), **inst.info())


class Locked(a.Instrument):
    """Evaluate a fixed radius without fitting to new signals."""
    def __init__(self, prefix, radius, seed):
        raw = np.column_stack((PRIMES[:len(prefix)], np.asarray(prefix, float)))
        packet, self.receipt = previous.borrow(raw, np.random.default_rng(seed))
        self.series = a.Dirichlet(packet[:, 0].astype(int), packet[:, 1])
        self.r = radius
        self.basis = np.exp(-np.outer(a.Z, self.series.log_n))
        self.grid = None

    def values(self, times):
        weight = np.exp((a.Z/8)**2)/a.Z/(8*2*np.pi)
        weight[[0, -1]] *= .5
        return 2*np.sum(self.integrand(times)*weight, axis=1).imag


def estimate(j, prefix, radius, triple):
    require(len(prefix) == 10 and len(triple) == 3 and PRIMES[10] == 31, "Leak")
    def hypothetical(v):
        return Locked([*prefix, v], radius, [538084, j]).values(triple)
    base = hypothetical(0.)
    slope = hypothetical(1.)-base
    check = hypothetical(-1.)
    require(np.allclose(check, base-slope, rtol=1e-9, atol=1e-10), "Not affine")
    norm = float(slope@slope)
    raw = -float(slope@base)/norm if norm else 0.
    guess = float(np.clip(raw, -2., 2.))
    return dict(value=guess, raw=raw, norm2=norm, before=float(base@base),
                after=float(np.linalg.norm(base+guess*slope)**2))


def ten_prefixes():
    data = load(STREAMS)
    require(data["sources"] == sources() and data["primes"] == list(PRIMES)
            and len(data["streams"]) == COUNT, "Arithmetic source")
    return [row[:10] for row in data["streams"]]


def readings(extra, workers):
    pin = origin()
    if extra:
        require((HERE/"guesses.json").is_file(), "Freeze the inverse test first")
        streams = load(STREAMS)["streams"]
        steps = STEPS[1:]
    else:
        streams, steps = ten_prefixes(), STEPS[:1]
    rows = [{} for _ in range(COUNT)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [(j, s[:n]) for n in steps for j, s in enumerate(streams)]
        for k, row in enumerate(pool.map(triple, jobs), 1):
            j = jobs[k-1][0]
            rows[j][str(row["n"])] = row
            if k % 20 == 0 or k == len(jobs):
                print(f"Triples {k}/{len(jobs)}", flush=True)
    require(pin == origin() and all(len(v) == len(steps) for v in rows), "Input drift")
    return dict(sources=pin, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("ten", "extra"))
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    extra = args.stage == "extra"
    record(EXTRA if extra else TEN, readings(extra, args.workers), args.write)

"""Take a stream of weights. Stop, change smoothing, or reveal the next prefix.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py truncated --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 adapt the instrument without consulting the comparison state
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical policy calibrated on a previous band
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from acquire import (HERE, OBSERVATIONS, PRIMES, STATES, digest, load, previous,
                     record, require, scan, sources)
from prime_observer import Dirichlet, gamma_log
from strict_match import comparison

PATH = (9, 10, 11, 13, 16)
BUDGETS = (9, 10, 11, 12, 13, 16)
WIDTHS = (4, 6, 8)
LIMIT = 4_000_000  # 0.004 at the recorded 1e-9 precision
BLIND = HERE / "blind.json"
FIXED = HERE / "fixed.json"
LINE = 2.5 + 1j*np.arange(-8*192, 8*192+1)/8
U = np.arange(5)*.08
KERNEL = np.exp(-(LINE[:, None]-.5)*np.r_[-U[::-1], U[1:]])
Z = 2. + 1j*np.arange(-8*48, 8*48+1)/8


@lru_cache(maxsize=580)
def coarse_factors(r):
    # The gamma factors on the coarse search grid are common to all streams.
    return np.exp(gamma_log(LINE, r)-gamma_log(2.5, r).real)


class Fit(previous.ReflectionModel):
    def defect(self, r):
        if not float(4*r).is_integer():
            return super().defect(r)
        h = ((self.spectrum*coarse_factors(r))@self.kernel).real
        norm = h@h
        return float(np.linalg.norm(h+h[::-1])**2/norm) if norm > 0 else np.inf


class Instrument:
    def __init__(self, weights, rng):
        raw = np.column_stack((PRIMES[:len(weights)], np.asarray(weights, float)))
        packet, self.receipt = previous.borrow(raw, rng)
        self.series = Dirichlet(packet[:, 0].astype(int), packet[:, 1])
        spectrum = self.series.evaluate(LINE)
        spectrum[[0, -1]] *= .5
        self.r, self.defect = Fit(KERNEL, LINE, spectrum).fit(152)
        self.basis = np.exp(-np.outer(Z, self.series.log_n))
        self.grid = None

    def integrand(self, t):
        s = .5+1j*np.asarray(t)
        args = s[:, None]+Z
        # Factor n^(-s-z) for reuse across quadrature nodes.
        dl = (np.exp(-np.outer(s, self.series.log_n))*self.series.coeff)@self.basis.T
        if len(t) > 1:
            unique, gather = np.unique(args.ravel(), return_inverse=True)
            logs = gamma_log(unique, self.r)[gather].reshape(args.shape)
        else:
            logs = gamma_log(args, self.r)
        return dl*np.exp(logs-gamma_log(s, self.r).real[:, None])

    def roots(self, width, count):
        weights = np.exp((Z/width)**2)/Z/(8*2*np.pi)
        weights[[0, -1]] *= .5

        def evaluate(t):
            if len(t) == 1:
                data = self.integrand(t)
            elif self.grid is not None and np.array_equal(self.grid[0], t):
                data = self.grid[1]
            else:
                data = self.integrand(t)
                self.grid = (np.array(t), data)
            return 2*np.sum(data*weights, axis=1).imag

        return scan(evaluate, count)

    def info(self):
        return dict(fitted_r=self.r, defect=self.defect, receipt=self.receipt)


def choose(roots):
    """The interface here returns triples only. No access to a fourth root."""
    triples = {str(a): roots(a) for a in (4, 6)}
    gaps = {"4_6": comparison(triples["4"], triples["6"], 3)}
    selected = None
    if gaps["4_6"] is not None and gaps["4_6"] <= LIMIT:
        selected = 6
    else:
        triples["8"] = roots(8)
        gaps["6_8"] = comparison(triples["6"], triples["8"], 3)
        if gaps["6_8"] is not None and gaps["6_8"] <= LIMIT:
            selected = 8
    return dict(triples=triples, gaps_ticks=gaps, chosen=selected)


def observe(next_weight, rng):
    """Only the next unread coefficient can be requested. A prefix is never refilled."""
    trace, prefix = [], []
    for n in PATH:
        while len(prefix) < n:
            prefix.append(next_weight())
        instrument = Instrument(prefix, rng)
        step = choose(lambda a: instrument.roots(a, 3))
        trace.append(dict(budget=n, **instrument.info(), **step))
        width = step["chosen"]
        if width is not None:
            prediction = instrument.roots(width, 4)
            require(prediction[:3] == step["triples"][str(width)], "Post-stop triple drift")
            return dict(trace=trace, budget=n, width=width, prediction=prediction)
    return dict(trace=trace, budget=PATH[-1], width=None, prediction=[])


def blind_job(item):
    i, values = item
    iterator = iter(values)
    return observe(iterator.__next__, np.random.default_rng([538042, i]))


def fixed_job(item):
    i, n, values = item
    instrument = Instrument(values[:n], np.random.default_rng([538043, i, n]))
    roots = {str(a): instrument.roots(a, 4) for a in WIDTHS}
    return dict(budget=n, **instrument.info(), predictions=roots)


def run(stage, workers):
    frozen = digest(OBSERVATIONS)
    data = load(OBSERVATIONS)
    require(data["sources"] == sources() and data["primes"] == list(PRIMES)
            and len(data["streams"]) == STATES and all(len(x) == max(PATH) for x in data["streams"]),
            "Unexpected input")
    streams = data["streams"]
    if stage == "truncated":
        # Do not send any withheld suffix to the worker, even as an iterator.
        decisions = load(BLIND)["rows"]
        streams = [x[:d["budget"]] for x, d in zip(streams, decisions, strict=True)]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if stage == "fixed":
            require(BLIND.is_file(), "Freeze the adaptive run first")
            jobs = [(i, n, x) for i, x in enumerate(streams) for n in BUDGETS]
            for k, reading in enumerate(pool.map(fixed_job, jobs), 1):
                if k % len(BUDGETS) == 1:
                    rows.append({})
                rows[-1][str(reading["budget"])] = reading
                if k % (16*len(BUDGETS)) == 0:
                    print(f"Fixed {k//len(BUDGETS)}/{STATES}", flush=True)
        else:
            for k, reading in enumerate(pool.map(blind_job, enumerate(streams)), 1):
                rows.append(reading)
                if k % 16 == 0:
                    print(f"{stage} {k}/{STATES}", flush=True)
    require(digest(OBSERVATIONS) == frozen and sources() == data["sources"], "Inputs changed")
    return dict(sources=sources(), streams_sha256=frozen, policy_sha256=digest(Path(__file__)),
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "truncated", "fixed"))
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(args.stage != "truncated" or not args.write, "Truncated replay is check-only")
    path = FIXED if args.stage == "fixed" else BLIND
    record(path, run(args.stage, args.workers), args.write)

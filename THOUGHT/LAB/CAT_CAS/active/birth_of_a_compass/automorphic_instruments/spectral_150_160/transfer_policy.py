"""Repeat the checked observer with the search ceiling extended to 162.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer_policy.py truncated --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 validate agreement checks outside their design panel
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical policy
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cohort_check import HERE, INPUTS, PRIMES, STATES, digest, load, previous, record, require, sources
import adaptive as a
import calibrated as c

BLIND = HERE / "blind.json"
FIXED = HERE / "fixed.json"


class Reader(a.Instrument):
    def __init__(self, prefix, rng, ceiling):
        raw = np.column_stack((PRIMES[:len(prefix)], np.asarray(prefix, float)))
        packet, self.receipt = previous.borrow(raw, rng)
        self.series = a.Dirichlet(packet[:, 0].astype(int), packet[:, 1])
        spectrum = self.series.evaluate(a.LINE)
        spectrum[[0, -1]] *= .5
        self.fits = []
        self.valid = False
        for step, kernel in ((.08, a.KERNEL), (.02, c.SMALL)):
            self.r, self.defect = a.Fit(kernel, a.LINE, spectrum).fit(ceiling)
            test = a.Fit(c.CHECKS[step], a.LINE, spectrum).defect(self.r)
            self.fits.append(dict(step=step, r=self.r, training=self.defect, held_out=test))
            if max(self.defect, test) <= c.LIMIT:
                self.valid = True
                break
        self.basis = np.exp(-np.outer(a.Z, self.series.log_n))
        self.grid = None


def observe(next_one, rng, ceiling=162):
    prefix, trace = [], []
    for n in a.PATH:
        while len(prefix) < n:
            prefix.append(next_one())
        inst = Reader(prefix, rng, ceiling)
        step = (a.choose(lambda width: inst.roots(width, 3)) if inst.valid
                else dict(chosen=None, triples={}, gaps_ticks={}))
        trace.append(dict(budget=n, fits=inst.fits, valid=inst.valid, **inst.info(), **step))
        width = step["chosen"]
        if width is not None:
            prediction = inst.roots(width, 4)
            require(prediction[:3] == step["triples"][str(width)], "Post-stop triple drift")
            return dict(trace=trace, width=width, budget=n, prediction=prediction)
    return dict(trace=trace, width=None, budget=a.PATH[-1], prediction=[])


def read_one(job):
    i, raw = job
    return observe(iter(raw).__next__, np.random.default_rng([538052, i]))


def fixed(job):
    i, n, raw = job
    inst = Reader(raw[:n], np.random.default_rng([538053, i, n]), 162)
    return dict(budget=n, valid=inst.valid, fit_calls=len(inst.fits), **inst.info(),
                prediction=inst.roots(8, 4))


def run(mode, workers):
    frozen = digest(INPUTS)
    data = load(INPUTS)
    streams = data["streams"]
    require(data["primes"] == list(PRIMES) and data["sources"] == sources()
            and len(streams) == STATES and all(len(x) == 16 for x in streams), "Unexpected inputs")
    if mode == "truncated":
        streams = [x[:r["budget"]] for x, r in zip(streams, load(BLIND)["rows"], strict=True)]
    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if mode == "fixed":
            require(BLIND.is_file(), "Freeze choices first")
            jobs = [(i, n, x) for i, x in enumerate(streams) for n in a.PATH]
            for k, row in enumerate(pool.map(fixed, jobs), 1):
                if k % len(a.PATH) == 1:
                    result.append({})
                result[-1][str(row["budget"])] = row
                if k % (20*len(a.PATH)) == 0:
                    print(f"Controls {k//len(a.PATH)}/{STATES}", flush=True)
        else:
            for k, row in enumerate(pool.map(read_one, enumerate(streams)), 1):
                result.append(row)
                if k % 20 == 0:
                    print(f"{mode} {k}/{STATES}", flush=True)
    require(frozen == digest(INPUTS) and data["sources"] == sources(), "Source drift")
    return dict(sources=data["sources"], streams_sha256=frozen, policy_sha256=digest(Path(__file__)),
                rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "fixed", "truncated"))
    parser.add_argument("--workers", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    require(args.stage != "truncated" or not args.write, "Truncated replay is check only")
    record(FIXED if args.stage == "fixed" else BLIND, run(args.stage, args.workers), args.write)

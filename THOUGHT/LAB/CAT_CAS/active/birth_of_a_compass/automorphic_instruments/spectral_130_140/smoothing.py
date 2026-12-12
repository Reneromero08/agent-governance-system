"""Compute matched pairs of prime-only estimates without wave or reference data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B smoothing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 intervention on the auxiliary function at fixed information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical calibration of finite prime readouts
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from panel import (ARITHMETIC, BUDGETS, HERE, PRIMES, STATES, digest, load, previous,
                   record, require, sources)
from prime_observer import Dirichlet, gamma_log
from reflection import critical_function
from strict_match import root_scan

PREDICTIONS = HERE / "predictions.json"
LINE = 2.5 + 1j*np.arange(-8*144, 8*144+1)/8
U = np.arange(5)*.08
KERNEL = np.exp(-(LINE[:, None]-.5)*np.r_[-U[::-1], U[1:]])


def sharper(series, radius, extent=18):
    """Keep the normalization and density in reflection.critical_function."""
    z = 2. + 1j*np.arange(-8*extent, 8*extent+1)/8
    weights = np.exp((z/4)**2)/z/(8*2*np.pi)
    weights[[0, -1]] *= .5

    def evaluate(t):
        s = .5+1j*np.asarray(t)
        arguments = s[:, None]+z
        unique, gather = np.unique(arguments.ravel(), return_inverse=True)
        dl = series.evaluate(unique)[gather].reshape(arguments.shape)
        gamma = np.exp(gamma_log(arguments, radius)-gamma_log(s, radius).real[:, None])
        return 2*np.sum(gamma*dl*weights, axis=1).imag
    return evaluate


def observe(item):
    index, samples, receipt = item
    series = Dirichlet(samples[:, 0].astype(int), samples[:, 1])
    spectrum = series.evaluate(LINE)
    spectrum[[0, -1]] *= .5
    radius, residual = previous.ReflectionModel(KERNEL, LINE, spectrum).fit(142)
    old = critical_function(series, radius)
    new = sharper(series, radius)
    roots = root_scan(old)
    t = np.array(roots)
    slope = (old(t+.0001)-old(t-.0001))/.0002
    return dict(index=index, r_fit=radius, defect=residual, receipt=receipt,
                G2=roots, G4=root_scan(new), extended=root_scan(sharper(series, radius, 36)),
                slope=slope.tolist(), residual_G4_at_G2=new(t).tolist())


def alerts(rows):
    """Only the first three roots enter. The spacing comparator uses adjacent gaps."""
    def change(row):
        if min(len(row["G2"]), len(row["G4"])) < 3:
            return True
        return max(abs(round(a*1e9)-round(b*1e9))
                   for a, b in zip(row["G2"][:3], row["G4"][:3], strict=True)) > 30000000

    def spacing(row):
        t = row["G2"]
        return min(t[1]-t[0], t[2]-t[1]) if len(t) >= 3 else 0.

    flagged = [r["index"] for r in rows if change(r)]

    def top(key):
        return sorted(r["index"] for r in sorted(rows, key=key)[:len(flagged)])

    return dict(disagreement=flagged, closest_spacing=top(spacing),
                highest_fitted_r=top(lambda r: -r["r_fit"]))


def predict(workers):
    frozen = digest(ARITHMETIC)
    packet = load(ARITHMETIC)
    forms = packet["forms"]
    require(packet["sources"] == sources() and packet["primes"] == list(PRIMES)
            and len(forms) == STATES and previous.LIMIT == 144, "Input mismatch")
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(3)[1])
    order = rng.permutation(STATES).tolist()
    runs = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n in BUDGETS:
            items = []
            for i in order:
                weights = np.array(forms[i]["weights"][:n], float)
                values, receipt = previous.borrow(np.column_stack((PRIMES[:n], weights)), rng)
                items.append((forms[i]["index"], values, receipt))
            rows = [None]*STATES
            for k, (i, row) in enumerate(zip(order, pool.map(observe, items), strict=True), 1):
                rows[i] = row
                if k % 25 == 0 or k == STATES:
                    print(f"{n} primes {k}/{STATES}", flush=True)
            runs[str(n)] = rows
    require(digest(ARITHMETIC) == frozen and sources() == packet["sources"], "Input drift")
    return dict(budgets=runs, alerts=alerts(runs["16"]), order=order, sources=sources(),
                inputs_sha256=frozen, predictor_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record(PREDICTIONS, predict(args.workers), args.write)

"""Cross-check the relocated fit by direct Bessel summation and independent scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_turning.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from decimal import Decimal as D
from math import log, pi
from pathlib import Path
import json

import numpy as np

HERE = Path(__file__).resolve().parent
PANELS = {"140_150": 112, "150_160": 122, "160_170": 126, "170_178": 109}
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
TOL = D(".03")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def packet(file):
    return json.loads(file.read_text(), parse_float=D)


def direct(prefix, r, mesh=192, limit=64):
    """Direct radial profile, using only the frozen radius and ten weights."""
    check(len(prefix) == len(PRIMES) and 31 <= limit < 31**2, "Inputs")
    # Build coefficients by factoring n individually. Represent the
    # constant and the coefficient of x in two separate columns.
    values = dict(zip(PRIMES, map(float, prefix), strict=True))
    weights = np.zeros((limit, 2))
    for n in range(1, limit+1):
        remaining = n
        factor = 1.
        for p, ap in values.items():
            older, current = 0., 1.
            while not remaining % p:
                remaining //= p
                older, current = current, ap*current-older
            factor *= current
        if remaining in (1, 31):
            weights[n-1, int(remaining == 31)] = n*factor
    u = log(2*pi*31/r)
    y = np.exp([-u, -.06, -.04, -.02, 0., .02, .04, .06, u])
    x = 2*pi*np.outer(y, np.arange(1, limit+1)).reshape(-1, 1)

    # Integrate exp(-x cosh(t) + irt) on a shifted line, using
    # the positive half by symmetry. Common exp(-theta*r) cancels.
    theta = 1.535
    t = np.arange(7*mesh+1)/mesh
    kernel = np.exp(-x*np.cos(theta)*np.cosh(t))*np.cos(r*t-x*np.sin(theta)*np.sinh(t))
    kernel[:, [0, -1]] *= .5
    radial = kernel.sum(axis=1).reshape(len(y), limit)/mesh
    profile = (radial@weights)*y[:, None]**1.5
    even = profile+profile[::-1]
    # Solve independently using SVD, without clipping the result.
    return float(np.linalg.lstsq(even[:, 1:], -even[:, 0], rcond=None)[0][0])


def winner(values, truth):
    best = min(values)
    return best <= TOL and best == values[truth] and values.count(best) == 1


def verify():
    fits = packet(HERE/"backtest.json")["panels"]
    reports = packet(HERE/"turning.json")["panels"]
    seen, errors, shifts = set(), [], []
    for key, count in PANELS.items():
        folder = HERE.parent/("spectral_"+key)
        data = packet(folder/"streams.json")
        check(data["primes"][:11] == [*PRIMES, 31], "Coordinate order")
        short = [row[:10] for row in data["streams"]]
        estimates = [direct(prefix, float(fit["fitted_r"]))
                     for prefix, fit in zip(short, fits[key], strict=True)]

        # Rejoin by ten coefficients alone, without a permutation seed or
        # any stored label assignment. Verify strict nearest in both directions.
        raw = packet(folder/"reference_inputs.json")["forms"]
        index = {tuple(z["coefficients"][p-1] for p in PRIMES): z for z in raw}
        truth = [index[tuple(s)] for s in short]
        ids = [row["index"] for row in truth]
        waves = {r["index"]: r["first_three"] for r in packet(folder/"waves.json")["forms"]}
        roots = {r["index"]: list(map(D, r["searches"][-1]["zeros"]))
                 for r in packet(folder/"references.json")["forms"]}
        panel = reports[key]
        rows = panel["rows"]
        check(len(rows) == len(index) == len(set(ids)) == len(ids) == count and
              set(ids) == waves.keys() == roots.keys() and not seen.intersection(ids), key)
        seen.update(ids)
        distances = [[max(abs(p-q) for p, q in zip(row["prediction"][:3], waves[i], strict=True))
                      for i in ids] for row in rows]
        fourth = []
        for j, (i, row) in enumerate(zip(ids, rows, strict=True)):
            predicted = row["prediction"]
            check(len(predicted) == 4 and 0 < predicted[0] < predicted[1] <
                  predicted[2] < predicted[3], "Ordinals")
            check(winner(distances[j], j) and winner([d[j] for d in distances], j), str(i))
            fourth.append(abs(predicted[3]-roots[i][3]))
            shifts.append(abs(D(str(estimates[j]))-row["p31"]["value"]))
            errors.append(abs(D(str(estimates[j]))-D(truth[j]["coefficients"][30])))
        check(max(fourth) <= TOL and max(fourth) == D(panel["maximum_fourth"]) and
              panel["end_to_end"] == count, "Fourth")
        for target in ("fixed", "p31", "p37"):
            diffs = [abs(r[target]["value"]-D(z["coefficients"][30]))
                     for r, z in zip(rows, truth, strict=True)]
            result = panel["stats"][target]
            check(sum(d <= D(".01") for d in diffs) == result["within_01"] and
                  abs(sum(diffs)/count-result["mean_abs"]) < D("1e-14"), target)
        print(key, count, "reciprocal matches and fourths, max discrepancy",
              max(shifts[-count:]), flush=True)
    check(max(shifts) < D("1e-7") and max(errors) < D(".01"), "Direct Bessel check")
    print(len(seen), "direct estimates, max difference vs fit", max(shifts),
          "mean and maximum catalogue error", sum(errors)/len(errors), max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    verify()

"""Recover two weights from the first twelve and freeze observable triples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit41.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from base41 import BANDS, P, check, finish, options, pins, require
from band170 import previous
from observe170 import Locked, a
from transfer_policy import c
from design import measure, point, solve

ARMS = ("primary", "joint", "inward", "zero")
SOURCES = ("fit41.py", "prefixes.json", "design.py",
           "../spectral_170_178/observe170.py", "../spectral_150_160/transfer_policy.py",
           "../spectral_140_150/adaptive.py", "../spectral_140_150/calibrated.py",
           "../spectral_140_150/acquire.py", "../prime_observer.py",
           "../hardening/instruments.py", "../hardening/strict_match.py", "../apparatus.py")


def calibrate(packet):
    spectrum = a.Dirichlet(P, packet).evaluate(a.LINE)
    spectrum[[0, -1]] *= .5
    model = a.Fit(c.SMALL, a.LINE, spectrum)
    r, defect = model.fit(184)
    choices = [(defect, r)]
    for start in (8., 183.75):
        local = minimize_scalar(lambda delta: model.defect(start+delta),
                                bounds=(0., .25), method="bounded", options={"xatol": 1e-11})
        choices.append((float(local.fun), float(start+local.x)))
    train, r = min(choices)
    held = a.Fit(c.CHECKS[.02], a.LINE, spectrum).defect(r)
    require(np.isfinite([train, r, held]).all(), "Fit failed")
    return r, train, held


def roots(prefix, row, arm, count):
    require(len(prefix) == len(P) and arm in ARMS and count in (3, 4), "Prediction inputs")
    both = point(row["estimates"][arm])
    if both is None:
        return []
    return Locked([*prefix, *both], row["r"], 538115).roots(8, count)


def fit(prefix):
    v = np.asarray(prefix, float)
    require(v.shape == (12,) and np.all(np.isfinite(v)), "Exactly twelve finite weights")
    packet, receipt = previous.borrow(v, np.random.default_rng(538114))
    require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Restoration")
    r, train, held = calibrate(packet)
    sites = measure(packet, r)
    require(np.isfinite(sites).all(), "Nonfinite readings")
    row = dict(r=r, training=train, held=held, sites=sites.tolist(), estimates=solve(sites),
               receipt=receipt)
    row["triples"] = {arm: roots(prefix, row, arm, 3) for arm in ARMS}
    return row


def arithmetic(workers, write):
    frozen = pins(*SOURCES)
    data = check("prefixes.json")
    require(tuple(data["primes"]) == P and set(data["panels"]) == set(BANDS), "Inputs")
    out = {}
    # Block Python file access during every prediction. The replay permutes
    # both band and row order without telling the worker which row it has.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
             patch("io.open", side_effect=ValueError("Unexpected file read")):
            for key in BANDS if write else reversed(BANDS):
                rows = data["panels"][key]
                result = list(pool.map(fit, rows if write else reversed(rows)))
                out[key] = result if write else result[::-1]
                print("Predicted", key, len(result), flush=True)
    finish("fits.json", frozen, write, panels=out)


if __name__ == "__main__":
    args = options(__doc__)
    arithmetic(args.workers, args.write)

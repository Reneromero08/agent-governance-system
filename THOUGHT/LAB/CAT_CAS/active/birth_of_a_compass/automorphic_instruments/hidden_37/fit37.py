"""Infer r and six estimates of the missing coefficient using only eleven inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit37.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from math import log, pi
from unittest.mock import patch

import numpy as np

from base37 import BANDS, P, check, finish, options, pins, require
from band170 import previous
from complete170 import Profile, a, c
from observe170 import Locked
from prime_observer import dirichlet_coefficients

ARMS = ("zero", "fixed", "p37")
SITES = ("fixed", "p31", "inward", "p37", "outward", "p41")
SOURCES = ("fit37.py", "prefixes.json", "../spectral_170_178/complete170.py",
           "../spectral_170_178/observe170.py", "../spectral_150_160/transfer_policy.py",
           "../spectral_140_150/adaptive.py", "../spectral_140_150/calibrated.py",
           "../spectral_140_150/acquire.py", "../prime_observer.py",
           "../hardening/instruments.py", "../hardening/strict_match.py", "../apparatus.py")


def spectrum(prefix, seed=538103):
    require(len(prefix) == len(P) and np.all(np.isfinite(np.asarray(prefix, float))),
            "Exactly eleven measured weights")
    packet, trace = previous.borrow(np.asarray(prefix, float), np.random.default_rng(seed))
    require(trace["before"] == trace["after"] and trace["changed"] > 0, "Tape restoration")
    base = a.Dirichlet(P, packet).evaluate(a.LINE)
    multipliers = dirichlet_coefficients(P, packet, limit=512//37)
    terms = 37*np.arange(1, 1+len(multipliers))
    slope = np.exp(-np.outer(a.LINE, np.log(terms)))@multipliers
    data = np.stack([base, slope])
    data[:, [0, -1]] *= .5
    return data, trace


def estimate(prefix, seed=538103):
    samples, receipt = spectrum(prefix, seed)
    model = Profile(c.SMALL, a.LINE, samples)
    r, residual = model.fit(180)
    train, x = model.project(r)
    held, _ = Profile(c.CHECKS[.02], a.LINE, samples).project(r, x)
    require(train == residual and np.isfinite(held), "Invalid fit")
    u = log(2*pi*37/r)
    offsets = (.08, log(2*pi*31/r), u-.02, u, u+.02, log(2*pi*41/r))
    estimates = {}
    for name, outer in zip(SITES, offsets, strict=True):
        coords = np.array([-outer, -.06, -.04, -.02, 0., .02, .04, .06, outer])
        kernel = np.exp(-(a.LINE[:, None]-.5)*coords)
        loss, value = Profile(kernel, a.LINE, samples).project(r)
        estimates[name] = dict(u=outer, value=value, residual=loss)
    require(abs(x-estimates["fixed"]["value"]) < 1e-10, "Fixed sites changed")
    return dict(r=r, training=train, held=held, locations=estimates, receipt=receipt)


def roots(prefix, row, arm, count):
    require(len(prefix) == 11 and arm in ARMS and count in (3, 4), "Prediction inputs")
    x = 0. if arm == "zero" else row["locations"][arm]["value"]
    return Locked([*prefix, x], row["r"], 538104).roots(8, count)


def fit(prefix):
    row = estimate(prefix)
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

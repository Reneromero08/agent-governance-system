"""Reconstruct prime-side finite sine sums before reading any wave or reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B profiles.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from guardbase import P, PRIMES, check, finish, options, pins, require
from band170 import BoundedContour
from fit47 import SOURCES as LEGACY, infer, measure, previous
from fit41 import a, c
from prime_observer import dirichlet_coefficients

SOURCE = ("profiles.py", "../hidden_47/base47.py", "../spectral_160_170/panel160.py",
          "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py",
          *("../hidden_47/"+s if not s.startswith("../") else s
            for s in LEGACY if s != "prefixes.json"))


def radius(packet):
    # Same fit as hidden_41, with the upper search limit extended to 188.
    spectrum = a.Dirichlet(P, packet).evaluate(a.LINE)
    spectrum[[0, -1]] *= .5
    model = a.Fit(c.SMALL, a.LINE, spectrum)
    r, defect = model.fit(188)
    candidates = [(defect, r)]
    for start in (8., 187.75):
        opt = minimize_scalar(lambda x: model.defect(start+x), bounds=(0., .25),
                              method="bounded", options={"xatol": 1e-11})
        candidates.append((float(opt.fun), float(start+opt.x)))
    fit, r = min(candidates)
    held = a.Fit(c.CHECKS[.02], a.LINE, spectrum).defect(r)
    require(np.isfinite([r, fit, held]).all(), "Nonfinite radius")
    return r, fit, held


def reconstruct(prefix, r, weights, contour):
    primes = (*P, 41, 43, 47)
    require(tuple(PRIMES[:15]) == primes, "Prime labels")
    coeffs = dirichlet_coefficients(primes, np.r_[prefix, np.clip(weights, -2., 2.)], limit=47)
    modes = np.arange(1, 48)
    y = np.exp(np.arange(1025)*(15/4096))
    k = contour.scaled_k(2*np.pi*np.outer(y, modes), r)
    signal = y**1.5*(k@(modes*coeffs))
    signal[0] = 0.
    norm = max(abs(signal))
    require(0 < norm < np.inf and np.isfinite(signal).all(), "Bad normalization")
    signal /= norm
    signal[[0, -1]] *= .5
    return np.rint(signal*2**52).astype(np.int64).tolist()


def observe(prefix, contour):
    x = np.asarray(prefix, float)
    require(x.shape == (12,) and np.isfinite(x).all(), "Unexpected inputs")
    packet, receipt = previous.borrow(x, np.random.default_rng(538133))
    require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Restoration")
    r, fit, held = radius(packet)
    estimated = infer(float(packet[0]), r, measure(packet, r))
    require(np.isfinite(estimated["raw"]).all(), "Predictions")
    return dict(receipt=receipt, r=r, train=fit, held=held, **estimated,
                b=reconstruct(packet, r, estimated["raw"], contour))


def run(args):
    src = pins(*SOURCE, "prefixes.json")
    inputs = check("prefixes.json")
    require(tuple(inputs["primes"]) == P, "Unexpected order")
    contour = BoundedContour.build(1.50, 1216)
    packets = inputs["packets"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
                patch("io.open", side_effect=ValueError("Unexpected file read")):
            seq = packets if args.write else packets[::-1]
            rows = list(pool.map(lambda x: observe(x, contour), seq))
    finish("fits.json", src, args.write, rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    run(options(__doc__))

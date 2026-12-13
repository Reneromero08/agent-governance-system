"""Estimate the missing weights and first triples without access to labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit47.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
import sys
from unittest.mock import patch
import numpy as np

from base47 import ARMS, HERE, P, check, finish, options, pins, require
from fit41 import SOURCES as BEFORE, Locked, calibrate, previous
from design import measure, solve
# Resolve the archived scorer imported by diagnosis within its original folder.
with patch.object(sys, "path", [str(HERE.parent/"hidden_41"), *sys.path]):
    from third import infer

SOURCES = ("fit47.py", "prefixes.json", "../hidden_41/third.py", "../hidden_41/diagnosis.py",
           "../hidden_41/score.py", "../hidden_41/nodes41.py", "../spectral_170_178/guess170.py",
           "../spectral_150_160/ambiguity.py",
           *(s if s.startswith("../") else "../hidden_41/"+s for s in BEFORE if s != "prefixes.json"))


def zeros(prefix, r, values, n):
    require(len(prefix) == 12 and len(values) == 3 and n in (3, 4), "Input format")
    v = [*prefix, *np.clip(values, -2., 2.)]
    return Locked(v, r, 538124).roots(8, n)


def fit(prefix):
    p = np.asarray(prefix, float)
    require(p.shape == (12,) and np.isfinite(p).all(), "Packet")
    packet, receipt = previous.borrow(p, np.random.default_rng(538123))
    require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Tape")
    r, train, held = calibrate(packet)
    sites = measure(packet, r)
    results = solve(sites)
    extra = infer(float(packet[0]), r, sites)
    pair = results["primary"]
    values = dict(three=extra["raw"], pair=[*pair["raw"], 0.],
                  all=[*results["all"]["raw"], 0.], zero=[0., 0., 0.])
    require(set(values) == set(ARMS) and np.isfinite(list(values.values())).all(), "Invalid fit")
    return dict(r=r, receipt=receipt, train=train, held=held, raw=values, sites=pair["sites"],
                condition=extra["condition"], triples={
                    a: zeros(prefix, r, values[a], 3) for a in ARMS})


def run(args):
    frozen = pins(*SOURCES)
    data = check("prefixes.json")
    require(tuple(data["primes"]) == P, "Labels")
    rows = data["packets"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected file read")), \
                patch("io.open", side_effect=ValueError("Unexpected file read")):
            values = list(pool.map(fit, rows if args.write else rows[::-1]))
    finish("fits.json", frozen, args.write, rows=values if args.write else values[::-1])


if __name__ == "__main__":
    run(options(__doc__))

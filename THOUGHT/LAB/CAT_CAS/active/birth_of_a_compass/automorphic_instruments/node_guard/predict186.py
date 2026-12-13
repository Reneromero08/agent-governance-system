"""Repeat the twelve-input fit, record instability and count before unblinding.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict186.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D
from unittest.mock import patch

import numpy as np

from band186 import P, check, finish, options, pins, require
from profiles import SOURCE, BoundedContour, observe, reconstruct
from window import fit_local
from enclose import Sine, isolate, scan
from nodes41 import decide

METHODS = ("narrow", "wide")
SRC = ("predict186.py", "window.py", "enclose.py", *SOURCE, "prefixes.json",
       "../hidden_41/nodes41.py", "../spectral_170_178/guess170.py",
       "../spectral_150_160/ambiguity.py", "../hardening/strict_match.py")


def warnings(x, y):
    diff = abs(D(str(x))-D(str(y)))
    return dict(delta=str(diff), warn=diff > D(".01"), call=(
        "safe" if diff <= D(".007") else "miss" if diff > D(".013") else "uncertain"))


def estimate(packet, contour):
    n = observe(packet, contour)
    x = np.asarray(packet, float)
    w = fit_local(x, n["r"], 224, 8)
    d = fit_local(x, n["r"], 192, 16)
    warning = warnings(n["raw"][2], w["raw"][2])
    w["b"] = reconstruct(x, w["r"], w["raw"], contour)
    for f in (n, w):
        wave = Sine(f["b"])
        f["screen"] = scan(wave, True)
        f["triple"] = isolate(wave, f["screen"], 3)
    return dict(narrow=n, wide=w, density=d, warning=warning)


def fit(args):
    src = pins(*SRC)
    payload = check("prefixes.json")
    require(tuple(payload["primes"]) == P, "Input structure")
    packets = payload["packets"]
    c = BoundedContour.build(1.50, 1216)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unscheduled read")), \
                patch("io.open", side_effect=ValueError("Unscheduled read")):
            rows = list(pool.map(lambda x: estimate(x, c), packets if args.write else packets[::-1]))
    finish("fits.json", src, args.write, rows=rows if args.write else rows[::-1])


def matching(write):
    src = pins(*SRC, "fits.json", "waves.json")
    rows = check("fits.json")["rows"]
    wave = [t["first_three"] for t in check("waves.json")["forms"]]
    matches = {m: decide(wave, [r[m]["triple"]["roots"] for r in rows]) for m in METHODS}
    finish("matches.json", src, write, matches=matches)


def fourth(write):
    src = pins(*SRC, "fits.json", "matches.json")
    require(set(check("matches.json")["matches"]) == set(METHODS), "Matches missing")
    forecasts = []
    for row in check("fits.json")["rows"]:
        values = {}
        for m in METHODS:
            d = row[m]
            q = isolate(Sine(d["b"]), d["screen"], 4)
            require(q["resolved"][:3] == d["triple"]["resolved"], "Triple changed")
            values[m] = q
        forecasts.append(values)
    finish("forecasts.json", src, write, rows=forecasts)


if __name__ == "__main__":
    args = options(__doc__, ("fit", "match", "fourth"))
    if args.stage == "fit":
        fit(args)
    elif args.stage == "match":
        matching(args.write)
    else:
        fourth(args.write)

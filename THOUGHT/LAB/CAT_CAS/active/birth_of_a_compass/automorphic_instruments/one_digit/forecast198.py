"""Read eleven and twelve packets in separate processes and seal predictions before matching.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast198.py short --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from unittest.mock import patch

import numpy as np

from band198 import ARMS, LONG, P, SHORT, WIDTH, check, finish, options, path, pins, require
from digitbase import HERE
from choose188 import blind_map, loan
from enclose import Sine, isolate, scan
import forecast194 as base
from gas196 import POINTS, pairs, product, radial
from prime_observer import dirichlet_coefficients
from profiles import BoundedContour
from search198 import band, column, locate, refine
from window import Dirichlet, grid

LINKS = ("forecast198.py", "search198.py", "gas196.py", "GAS196.md", "ablate196.py",
         *(n for n in base.LINKS if not n.endswith(".json")))


def signal(x, r, contour):
    n = np.arange(1, 48)
    y = np.exp(np.arange(1025)*(15/4096))
    c = dirichlet_coefficients(P[:len(x)], x, limit=47)
    k = contour.scaled_k(2*np.pi*np.outer(y, n), r)
    b = y**1.5*(k@(n*c))
    b[0] = 0.
    norm = max(abs(b))
    require(0 < norm < np.inf and np.isfinite(b).all(), "Wave normalization")
    b /= norm
    b[[0, -1]] *= .5
    return np.rint(b*2**52).astype(np.int64).tolist()


def forecast(x, fit, contour):
    r = fit["wide"]["r"]
    b = signal(x, r, contour)
    f = Sine(b)
    screen = scan(f, True)
    return dict(fit=fit, b=b, screen=screen, triple=isolate(f, screen, 3),
                used=len(x), ratios=radial(b, r))


def predict(packet, contour):
    x, receipt = loan([v/10**6 for v in packet])
    s = Dirichlet(P[:len(x)], x).evaluate(grid(WIDTH, 8)[0])
    regular = locate(s, .02)
    ordinary = dict(**regular, receipt=receipt, wide=refine(s, regular["global_r"]))
    if len(x) == 12:
        arms = dict(twelve=forecast(x, ordinary, contour), drop=forecast(x[:11], ordinary, contour))
    else:
        require(len(x) == 11, "Unexpected number of measurements")
        extra = column(x, s)
        arms = dict(plain=forecast(x, ordinary, contour))
        for arm, search in (("project", regular), ("inner", locate(s, .01))):
            fit = dict(**search, receipt=receipt, wide=refine(s, search["global_r"], extra))
            arms[arm] = forecast(x, fit, contour)
    return arms, product(x)


def run(args):
    short = args.stage == "short"
    source, k, arms = ("eleven.json", 11, SHORT) if short else ("public.json", 12, LONG)
    src = pins(*LINKS, source)
    # Only read the designated packet file. Validate ancestral hashes in scoring.
    data = json.loads((HERE/path(source)).read_bytes())
    packets = data["packets"]
    require(tuple(data["primes"]) == P[:k] and len(packets) >= 10 and all(
        len(x) == k and all(type(y) is int for y in x) for x in packets), "Packet shape")
    contour = BoundedContour.build(1.50, 1216)
    with band():
        jobs = blind_map(lambda x: predict(x, contour), packets, args)
    results, products = zip(*jobs, strict=True)
    require(all(set(t) == set(arms) for t in results), "Incomplete prediction")
    rows = {a: [t[a] for t in results] for a in arms}
    finish(args.stage+".json", src, args.write, rows=rows, products=products, points=pairs(POINTS[1:]))


def combine(write):
    src = pins(*LINKS, "short.json", "long.json")
    a, b = (check(s+".json") for s in ("short", "long"))
    require(a["points"] == b["points"] == pairs(POINTS[1:]), "Ratio sites")
    rows = {**a["rows"], **b["rows"]}
    require(set(rows) == set(ARMS), "Arm list")
    finish("predictions.json", src, write, rows=rows)


if __name__ == "__main__":
    args = options(__doc__, ("short", "long", "combine", "match", "fourth"))
    if args.stage in ("short", "long"):
        run(args)
    elif args.stage == "combine":
        combine(args.write)
    else:
        with patch.multiple(base, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            (base.match if args.stage == "match" else base.fourth)(args.write)

"""Cross-check 37 via direct Bessel sums and compute responses to 41 and 43.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B direct37.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from math import log, pi
import numpy as np

from base37 import BANDS, P, check, finish, options, pins, require

OFFSETS = ("inward", "p37", "outward")


def factor(prefix, last):
    # Separate the coefficients of the known series and the three directions.
    require(len(prefix) == 11 and 43 <= last < 37**2, "Unexpected series")
    labels = (1, 37, 41, 43)
    weights = np.zeros((last, len(labels)))
    for n in range(1, last+1):
        rest = n
        scale = 1.
        for p, x in zip(P, prefix, strict=True):
            prev, cur = 0., 1.
            while rest % p == 0:
                rest //= p
                prev, cur = cur, float(x)*cur-prev
            scale *= cur
        if rest in labels:
            weights[n-1, labels.index(rest)] = n*scale
    return weights


def direct(prefix, r, mesh=192, last=64):
    u = log(2*pi*37/r)
    y = np.exp([-.06, -.04, -.02, 0., .02, .04, .06, -(u-.02), u-.02,
                -u, u, -(u+.02), u+.02])
    z = (2*pi*np.outer(y, np.arange(1, last+1))).reshape(-1, 1)
    # The same overall exp(-theta*r) cancels from all projections.
    theta = 1.535
    t = np.arange(7*mesh+1)/mesh
    kernel = np.exp(-z*np.cos(theta)*np.cosh(t))*np.cos(r*t-z*np.sin(theta)*np.sinh(t))
    kernel[:, [0, -1]] *= .5
    bessel = kernel.sum(axis=1).reshape(len(y), last)/mesh
    h = (bessel@factor(prefix, last))*y[:, None]**1.5
    result = {}
    for j, arm in enumerate(OFFSETS):
        profile = np.vstack([h[7+2*j], h[:7], h[8+2*j]])
        even = profile+profile[::-1]
        d37 = even[:, 1:2]
        projection = np.linalg.lstsq(d37, even[:, [0, 2, 3]], rcond=None)[0][0]
        result[arm] = dict(value=float(np.clip(-projection[0], -2., 2.)),
                           from41=float(projection[1]), from43=float(projection[2]))
    return result


def evaluate(workers, write):
    frozen = pins("direct37.py", "DIAGNOSTIC.md", "fits.json", "prefixes.json")
    inputs = check("prefixes.json")["panels"]
    fits = check("fits.json")["panels"]
    panels, maximum = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key in BANDS:
            rows = fits[key]
            require(len(rows) == len(inputs[key]), "Panel size")
            out = list(pool.map(direct, inputs[key], [r["r"] for r in rows]))
            gaps = {name: max(abs(y[name]["value"]-r["locations"][name]["value"])
                              for y, r in zip(out, rows, strict=True)) for name in OFFSETS}
            print(key, "max difference vs inverse Mellin", gaps, flush=True)
            panels[key] = out
            maximum[key] = gaps
    finish("direct.json", frozen, write, panels=panels, discrepancies=maximum)


if __name__ == "__main__":
    args = options(__doc__)
    evaluate(args.workers, args.write)

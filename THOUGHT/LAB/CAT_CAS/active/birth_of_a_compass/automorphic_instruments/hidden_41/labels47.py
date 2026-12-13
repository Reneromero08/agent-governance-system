"""Recompute the two collocation solutions to retain the term at 47.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B labels47.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from base41 import PRIOR, NEW, check, finish, folder, load, options, pins, require
from band170 import BoundedContour
from collocation import Geometry


def grid(heights, modes, count, theta, nodes):
    return Geometry.sample(heights, modes, count), BoundedContour.build(theta, nodes)


def compute(scheme, radius, saved):
    g, contour = scheme
    a = (g.raw_sine*contour.scaled_k(g.raw_y, radius) -
         g.reduced_sine*contour.scaled_k(g.reduced_y, radius))
    norms = np.linalg.norm(a[:, 1:], axis=0)
    b, _, rank, _ = np.linalg.lstsq(a[:, 1:]/norms, -a[:, 0], rcond=1e-13)
    require(rank == len(norms), "Collocation rank")
    v = np.r_[1., b/norms]
    discrepancy = float(np.max(abs(v[:45]-saved)))
    return dict(value=float(v[46]), max45=discrepancy)


def compare(t):
    row, first, second = t
    a = compute(first, row["r"], row["first"])
    b = compute(second, row["second_r"], row["second"])
    gap = abs(a["value"]-b["value"])
    return dict(index=row["index"], first=a, second=b, gap=gap,
                flagged=gap > 1e-5 or max(a["max45"], b["max45"]) > 1e-10)


def main(args):
    frozen = pins("labels47.py", "scan41.py", "EXTENSION.md", "candidates.json",
                  "../hidden_37/candidates.json", "../hidden_37/discover.py",
                  "../spectral_160_170/panel160.py", "../spectral_60_70/accurate_wave.py",
                  "../hardening/collocation.py", "third.json")
    require(frozen["third.json"] == "74238b1e19f93eaf7c2654a0fc13782ba3829080327660e17ef6d4061d8ced58",
            "Exploratory predictions changed")
    check("third.json")
    first = grid((.59, .67), 64, 160, 1.531, 1344)
    second = grid((.61, .69), 63, 182, 1.52, 1472)
    panels = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in (PRIOR, NEW):
            rows = load(folder(k)+"candidates.json")["forms"]
            jobs = [(t, first, second) for t in rows]
            values = list(pool.map(compare, jobs if args.write else reversed(jobs)))
            panels[k] = values if args.write else values[::-1]
            print(k, len(values), "max gap", max(v["gap"] for v in values),
                  "flags", sum(v["flagged"] for v in values), flush=True)
    finish("labels47.json", frozen, args.write, panels=panels)


if __name__ == "__main__":
    main(options(__doc__))

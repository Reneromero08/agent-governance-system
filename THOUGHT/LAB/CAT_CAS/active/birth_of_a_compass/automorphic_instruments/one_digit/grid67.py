"""Recompute both full collocation grids and retain only one further prime weight.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grid67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from band204 import check, finish, options, pins, require
from collocation import Geometry
from band170 import BoundedContour
from grid204 import GRIDS, SIDES, build, SOURCES as EARLIER

SOURCES = ("grid67.py", "grids.json", "forecast67.json", *EARLIER)


def solve(form, side, grid):
    g, contour = grid
    r = form["r" if side == "first" else "second_r"]
    a = g.raw_sine*contour.scaled_k(g.raw_y, r)-g.reduced_sine*contour.scaled_k(g.reduced_y, r)
    scale = np.linalg.norm(a[:, 1:], axis=0)
    b, _, rank, sv = np.linalg.lstsq(a[:, 1:]/scale, -a[:, 0], rcond=1e-13)
    c = np.r_[1., b/scale]
    require(np.isfinite(c).all(), "Nonfinite reference")
    residual = np.linalg.norm(a@c)/np.linalg.norm(a[:, 0])
    gap = np.max(np.abs(c[:47]-form[side]))
    result = dict(r=r, terms=len(c), rank=int(rank), condition=float(sv[0]/sv[-1]),
                residual=float(residual), through47=float(gap), primes={str(p): float(c[p-1]) for p in (53, 59, 61)})
    return result, float(c[66])


def reference(args):
    src = pins(*SOURCES)
    check("forecast67.json")
    previous = {g["index"]: g for g in check("grids.json")["rows"]}
    forms = check("catalogue.json")["forms"]
    grids = list(map(lambda rule: build(*rule), GRIDS))

    def pair(f):
        values = {}
        for side, grid in zip(SIDES, grids, strict=True):
            old, values[side] = solve(f, side, grid)
            require(old == previous[f["index"]][side], "Grid replay")
        return dict(index=f["index"], **values)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for q in pool.map(pair, forms if args.write else forms[::-1]):
            rows.append(q)
            if len(rows)%5 == 0:
                print("Reference at 67", len(rows), flush=True)
    finish("reference67.json", src, args.write, grids=GRIDS, rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    reference(options(__doc__))

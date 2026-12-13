"""Compute lower collocation grids and separate sine projections after a forecast freeze.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grids206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from band206 import check, finish, options, pins, require
from forecast206 import LINKS
from grid204 import build, SIDES
from verify67 import SOLVES, DIRECT

PRIMES = ("53", "59", "61", "67", "71")
PROJECT = {"67": DIRECT, "71": ((.464,), 71, *DIRECT[2:])}
SRC = ("grids206.py", "grid204.py", "verify67.py", "CHECK67.md", *LINKS, "catalogue.json", "predictions.json")


def solve(grid, form, side):
    g, contour = grid
    r = form["r" if side == "first" else "second_r"]
    m = g.raw_sine*contour.scaled_k(g.raw_y, r)-g.reduced_sine*contour.scaled_k(g.reduced_y, r)
    scale = np.linalg.norm(m[:, 1:], axis=0)
    x, _, rank, sv = np.linalg.lstsq(m[:, 1:]/scale, -m[:, 0], rcond=1e-13)
    c = np.r_[1., x/scale]
    require(np.isfinite(c).all(), "Nonfinite coefficients")
    residual = np.linalg.norm(m@c)/np.linalg.norm(m[:, 0])
    gap = np.max(np.abs(c[:47]-form[side]))
    return dict(r=r, rank=int(rank), terms=len(c), condition=float(sv[0]/sv[-1]),
                residual=float(residual), through47=float(gap),
                primes={p: float(c[int(p)-1]) for p in PRIMES})


def project(grid, form, p):
    g, contour = grid
    r = form["second_r"]
    modes = g.reduced_sine[:, :47]*contour.scaled_k(g.reduced_y[:, :47], r)
    y = modes@form["second"]
    j = int(p)-1
    u = g.raw_sine[:, j]
    den = (u@u)*contour.scaled_k(g.raw_y[:1, j], r)[0]
    require(den != 0 and np.isfinite(den), "Projection degeneracy")
    return float((u@y)/den)


def run(args):
    src = pins(*SRC)
    check("predictions.json")
    forms = check("catalogue.json")["forms"]
    systems = [build(*rule) for rule in SOLVES]
    direct = {p: build(*rule) for p, rule in PROJECT.items()}

    def task(f):
        solves = {k: solve(g, f, k) for k, g in zip(SIDES, systems, strict=True)}
        extra = {p: project(g, f, p) for p, g in direct.items()}
        return dict(index=f["index"], **solves, project=extra)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(task, forms if args.write else forms[::-1]):
            rows.append(row)
            if len(rows)%4 == 0:
                print("Grids", len(rows), flush=True)
    finish("grids.json", src, args.write, solves=SOLVES, projection=PROJECT,
           rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    run(options(__doc__))

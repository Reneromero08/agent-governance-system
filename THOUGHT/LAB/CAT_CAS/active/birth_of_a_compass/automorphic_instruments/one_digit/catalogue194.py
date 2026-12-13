"""Compare independent matrix and scalar proposals before fitting any prime packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B catalogue194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from band194 import CEILING, LOW, P, check, finish, options, pins, require
from digitbase import micro
from scan188 import Grid, Operator, STEP, hecke
from pencil192 import SETTINGS, SOURCE, pair, project
from scipy.optimize import minimize_scalar

OFFSET = LOW-178
LINKS = ("catalogue194.py", *SOURCE)


class Physical(Grid):
    """Grid interpolates on 178 to 180 and adds ten on exit. Shift both ends."""
    def matrix(self, r):
        return Operator.matrix(self, r+OFFSET)

    def improve(self, local):
        z, err, x = super().improve(local)
        return z+(OFFSET-10), err, x


def refined(grid, j):
    # project() labels the left edge as 192. Only the label is translated.
    # The pencil matrices themselves come from the physical grid at 194 to 196.
    data = project(grid, 538181+j)
    rows = data["proposals"]
    for row in rows:
        row["projected"] += LOW-192
        r = row["projected"]-OFFSET
        opt = minimize_scalar(lambda u: grid.fit(r+u)[0], bounds=(-.000075, .000075),
                              method="bounded", options={"xatol": 1e-14})
        require(opt.success and np.isfinite(opt.fun), "Invalid minimum")
        row.update(local=float(r+opt.x), error=float(opt.fun))
    kept = []
    for i in sorted(range(len(rows)), key=lambda k: (rows[k]["error"], k)):
        row = rows[i]
        near = [k for k in kept if abs(rows[k]["local"]-row["local"]) <= 1e-7]
        if near:
            row.update(action="duplicate proposal", other=near[0])
        else:
            kept.append(i)
    exact = []
    for i in sorted(kept, key=lambda k: rows[k]["local"]):
        row = rows[i]
        if row["error"] > 1e-4:
            row.update(action="large interpolated residual")
            continue
        r, err, x = grid.improve(row["local"])
        h = hecke(x)
        bad = [s for s, flag in [
            ("outside", not LOW <= r < CEILING), ("residual", err > 1e-6),
            ("Hecke", h > 1e-5), ("duplicate", any(abs(r-f["r"]) <= 1e-7 for f in exact))] if flag]
        row.update(action="rejected" if bad else "refined", r=r, residual=err, hecke=h, reasons=bad)
        if not bad:
            exact.append(dict(proposal=i, r=r, coefficients=x.tolist(), residual=err, hecke=h))
    data.update(accepted=exact)
    return data


def assemble(x, y, method):
    return dict(r=x["r"], second_r=y["r"], first=x["coefficients"], second=y["coefficients"],
                first_residual=x["residual"], second_residual=y["residual"], origin=method,
                hecke=max(x["hecke"], y["hecke"]), coefficient_gap=max(
                    abs(a-b) for a, b in zip(x["coefficients"], y["coefficients"], strict=True)))


def scalar(a, b, write, pool):
    mesh = 178+np.arange(-4, 805)*STEP
    values = [a.fit(r)[0] for r in mesh]
    starts = sorted(a.refine(float(mesh[j])) for j in range(1, len(mesh)-1)
                    if values[j] <= min(values[j-1], values[j+1]))

    def attempt(local):
        def solve(grid, t):
            r, e, x = grid.improve(t)
            return dict(r=r, residual=e, coefficients=x.tolist(), hecke=hecke(x))
        row = assemble(solve(a, local), solve(b, b.refine(local)), "scalar")
        return dict(row, start=local+OFFSET)

    cases = list(pool.map(attempt, starts if write else starts[::-1]))
    kept, bad = [], []
    for f in (cases if write else cases[::-1]):
        r, s = f["r"], f["second_r"]
        errors = [name for name, flag in [
            ("outside", not (LOW <= r < CEILING and LOW <= s < CEILING)),
            ("residual", max(f["first_residual"], f["second_residual"]) > 1e-6),
            ("radius", abs(r-s) > 1e-6), ("coefficient", f["coefficient_gap"] > 1e-5),
            ("Hecke", f["hecke"] > 1e-5), ("duplicate", any(abs(r-t["r"]) <= 1e-7 for t in kept))]
                  if flag]
        if errors:
            bad.append(dict(f, reasons=errors))
        else:
            kept.append(f)
    return dict(minima=len(starts), accepted=kept, rejected=bad)


def merge(matrix, sampled):
    def compact(form):
        return dict(r=form["r"], coefficients=form["first"])
    graph = pair(list(map(compact, matrix)), list(map(compact, sampled)))
    flags, extra = [], []
    for j, y in enumerate(sampled):
        near = [i for i, ids in enumerate(graph["candidates"]) if j in ids]
        if not near:
            extra.append(y)
        elif len(near) != 1 or len(graph["candidates"][near[0]]) != 1:
            flags.append(dict(scalar=j, matrix=near, reason="ambiguous"))
        else:
            x = matrix[near[0]]
            gap = max(abs(a-b) for side in ("first", "second")
                      for a, b in zip(x[side], y[side], strict=True))
            if gap > 1e-5:
                flags.append(dict(scalar=j, matrix=near, reason="coefficient", gap=gap))
    union = sorted(matrix+extra, key=lambda row: row["r"])
    return [dict(row, index=k) for k, row in enumerate(union, 1)], graph, flags


def run(args):
    src = pins(*LINKS)
    grids = [None, None]
    projections = [None, None]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j in ((0, 1) if args.write else (1, 0)):
            grids[j] = Physical(*SETTINGS[j], pool)
            projections[j] = refined(grids[j], j)
        plain = scalar(*grids, args.write, pool)
    left, right = [g["accepted"] for g in projections]
    result = pair(left, right)
    matrix = [assemble(left[p["left"]], right[p["right"]], "matrix") for p in result["pairs"]]
    forms, comparison, flags = merge(matrix, plain["accepted"])
    covered = not comparison["right_unpaired"] and not flags
    print("Matrix", len(left), len(right), "paired", len(matrix), "scalar", plain["minima"],
          len(plain["accepted"]), "union", len(forms), "flags", flags, flush=True)
    finish("survey.json", src, args.write, projections=projections, pairing=result,
           scalar=plain, overlap=comparison, flags=flags, covered=covered)
    src = pins(*LINKS, "survey.json")
    finish("catalogue.json", src, args.write, forms=forms)
    require(len(forms) >= 10, "Too few candidates")
    src = pins(*LINKS, "catalogue.json")
    order = np.random.default_rng(538193).permutation(len(forms))
    packets = [[micro(forms[j]["first"][p-1]) for p in P] for j in order]
    require(len(set(map(tuple, packets))) == len(forms), "Repeated input")
    finish("public.json", src, args.write, primes=P, packets=packets)
    finish("seeds.json", src, args.write, forms=[
        dict(index=f["index"], r=format(f["r"], ".6f")) for f in forms])


if __name__ == "__main__":
    run(options(__doc__))

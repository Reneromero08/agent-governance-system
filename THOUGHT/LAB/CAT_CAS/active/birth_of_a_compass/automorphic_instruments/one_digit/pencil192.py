"""Search every spectral cell with two independent projections of the matrix pencil.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pencil192.py generate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import eigvals
from scipy.optimize import minimize_scalar

from band192 import require, options
from digitbase import finish, pins
from reference192 import SCAN, OFFSET, Shifted, hecke
from discover import HALF

SETTINGS = (((.63, .70), 66, 156, 1.532, 224), ((.65, .72), 65, 172, 1.537, 248))
SOURCE = ("pencil192.py", "MATRIX.md", "reference192.py", "band192.py", *SCAN)


def project(grid, seed):
    count, n, m = grid.poly.shape
    scale = np.linalg.norm(grid.poly, axis=(0, 1))
    require(np.all(scale > 0) and n >= m, "Matrix shape")
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, m)))
    pol = q.T @ (grid.poly/scale)
    t = np.arange(801)/400-1
    boundary = (chebvander(t/HALF, count-1)@pol.reshape(count, -1)).reshape(801, m, m)
    candidates = []
    finite = 0
    for k, (u, v) in enumerate(zip(boundary[:-1], boundary[1:], strict=True)):
        values = eigvals(-u, v-u)
        finite += int(np.count_nonzero(np.isfinite(values)))
        for x in values:
            if np.isfinite(x) and -.5 <= x.real <= 1.5 and abs(x.imag) <= .1:
                candidates.append(dict(cell=k, projected=float(192+(k+x.real)/400),
                                       imag=float(x.imag/400)))
    print("Projected", seed, "roots", len(candidates), flush=True)
    return dict(m=m, n=n, seed=seed, tested=m*800, finite=finite, proposals=candidates)


def refine(grid, data):
    candidates = data["proposals"]
    for row in candidates:
        r = row["projected"]-OFFSET
        opt = minimize_scalar(lambda u: grid.fit(r+u)[0], bounds=(-.000075, .000075),
                              method="bounded", options={"xatol": 1e-14})
        require(opt.success and np.isfinite(opt.fun), "Invalid minimum")
        row.update(local=float(r+opt.x), error=float(opt.fun))
    kept = []
    for i in sorted(range(len(candidates)), key=lambda j: (candidates[j]["error"], j)):
        row = candidates[i]
        near = [j for j in kept if abs(candidates[j]["local"]-row["local"]) <= 1e-7]
        if near:
            row.update(action="duplicate proposal", other=near[0])
        else:
            kept.append(i)
    exact = []
    for i in sorted(kept, key=lambda j: candidates[j]["local"]):
        row = candidates[i]
        if row["error"] > 1e-4:
            row.update(action="large interpolated residual")
            continue
        r, err, x = grid.improve(row["local"])
        h = hecke(x)
        bad = [name for name, reject in [
            ("outside", not 192 <= r < 194), ("residual", err > 1e-6),
            ("Hecke", h > 1e-5), ("duplicate", any(abs(r-f["r"]) <= 1e-7 for f in exact))] if reject]
        row.update(action="rejected" if bad else "refined", r=r, residual=err, hecke=h, reasons=bad)
        if not bad:
            exact.append(dict(proposal=i, r=r, coefficients=x.tolist()))
    data.update(accepted=exact)
    print("Verified on full grid", len(exact), flush=True)
    return data


def pair(left, right):
    graph = [[j for j, y in enumerate(right) if abs(x["r"]-y["r"]) <= 1e-6] for x in left]
    pairs, failed = [], []
    for i, ids in enumerate(graph):
        if len(ids) != 1 or sum(ids[0] in arr for arr in graph) != 1:
            continue
        j = ids[0]
        gap = max(abs(a-b) for a, b in zip(left[i]["coefficients"], right[j]["coefficients"], strict=True))
        row = dict(left=i, right=j, coefficient_gap=gap)
        (pairs if gap <= 1e-5 else failed).append(row)
    return dict(candidates=graph, pairs=pairs, disagree=failed,
                left_unpaired=sorted(set(range(len(left)))-{x["left"] for x in pairs}),
                right_unpaired=sorted(set(range(len(right)))-{x["right"] for x in pairs}))


def run(args):
    source = pins(*SOURCE)
    results = [None, None]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j in ((0, 1) if args.write else (1, 0)):
            grid = Shifted(*SETTINGS[j], pool)
            results[j] = refine(grid, project(grid, 538181+j))
    matches = pair(*(x["accepted"] for x in results))
    print("Pairs", len(matches["pairs"]), "unpaired", matches["left_unpaired"], matches["right_unpaired"])
    finish("pencil.json", source, args.write, grids=results, pairing=matches)


if __name__ == "__main__":
    run(options(__doc__, ("generate",)))

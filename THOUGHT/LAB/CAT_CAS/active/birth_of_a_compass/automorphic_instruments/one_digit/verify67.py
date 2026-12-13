"""Check 67 by two lower collocation solves and one direct projected sine.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from math import fsum
import numpy as np

from band204 import check, finish, options, pins, require
from grid204 import GRIDS, SIDES, build
from score67 import SOURCE, RULES, stat

SOLVES = (((.465, .535), 104, 244, .29, 1.534, 256),
          ((.48, .55), 100, 232, .77, 1.539, 272))
DIRECT = ((.492,), 67, 320, .43, 1.528, 288)
SRC = ("verify67.py", "CHECK67.md", "score67.json", "catalogue.json", *SOURCE)


def column(g, contour, r):
    return (g.raw_sine[:, 66]*contour.scaled_k(g.raw_y[:, 66], r) -
            g.reduced_sine[:, 66]*contour.scaled_k(g.reduced_y[:, 66], r))


def norm(c, r, contour):
    # Undo the grid-specific exponential scaling before comparing the two sets.
    return float(np.linalg.norm(c)*np.exp((np.pi/2-contour.angle)*r))


def solve(grid, form, side, old):
    g, contour = grid
    r = form["r" if side == "first" else "second_r"]
    m = g.raw_sine*contour.scaled_k(g.raw_y, r)-g.reduced_sine*contour.scaled_k(g.reduced_y, r)
    scale = np.linalg.norm(m[:, 1:], axis=0)
    x, _, rank, sv = np.linalg.lstsq(m[:, 1:]/scale, -m[:, 0], rcond=1e-13)
    c = np.r_[1., x/scale]
    require(np.isfinite(c).all(), "Nonfinite coefficients")
    residual = np.linalg.norm(m@c)/np.linalg.norm(m[:, 0])
    earlier = np.max(np.abs(c[:47]-form[side]))
    gap = max(abs(c[int(p)-1]-v) for s in SIDES for p, v in old[s]["primes"].items())
    ok = rank == len(x) and residual <= 1e-6 and earlier <= 1e-5 and gap <= 1e-6
    return dict(value=float(c[66]), norm=norm(m[:, 66], r, contour), rank=int(rank),
                condition=float(sv[0]/sv[-1]), residual=float(residual), through47=float(earlier),
                extra=float(gap), ok=bool(ok))


def project(grid, form):
    g, contour = grid
    r = form["second_r"]
    modes = g.reduced_sine[:, :47]*contour.scaled_k(g.reduced_y[:, :47], r)
    y = modes@form["second"]
    u = g.raw_sine[:, 66]
    den = (u@u)*contour.scaled_k(g.raw_y[:1, 66], r)[0]
    require(den != 0 and np.isfinite(den), "Projection degeneracy")
    return float((u@y)/den)


def grade(rows, k, forecasts, tests):
    primary = [t for t in rows if not forecasts[t["index"]]["diagnostic"]]
    changed = [t for t in primary if tests[t["index"]]["changed"]]
    def errors(t):
        q = forecasts[t["index"]]
        return [v-t["values"][k] for v in (q["difference"]["contrast"], q["joint"]["raw"][-1])]

    def stats(group):
        return dict(zip(("contrast", "joint"), map(stat, zip(*(errors(t) for t in group), strict=True)), strict=True))

    def residual(t, name, side):
        i = t["index"]
        return (tests[i][side]["errors"][name][1] -
                forecasts[i]["original"][name]["response"][1]*t["values"][k])

    def removal(name, side):
        return 1-fsum(residual(t, name, side)**2 for t in changed)/fsum(
            tests[t["index"]][side]["errors"][name][1]**2 for t in changed)

    oracle = {s: {name: removal(name, s) for name in RULES} for s in SIDES}
    summary = stats(primary)
    a, b = summary["contrast"], summary["joint"]
    return dict(primary=summary, supplement=stats([t for t in rows if forecasts[t["index"]]["diagnostic"]]),
                errors={str(t["index"]): errors(t) for t in rows}, oracle=oracle,
                replication=(a["passed"], b["passed"]) == (27, 23) and a["mse"] < b["mse"])


def run(args):
    src = pins(*SRC)
    forms = check("catalogue.json")["forms"]
    previous = {t["index"]: t for t in check("grids.json")["rows"]}
    grids = [build(*rule) for rule in SOLVES]
    original = [build(*rule) for rule in GRIDS]
    direct = build(*DIRECT)

    def task(f):
        i = f["index"]
        solves = {s: solve(g, f, s, previous[i]) for s, g in zip(SIDES, grids, strict=True)}
        norms = [norm(column(g, c, f[j]), f[j], c)
                 for (g, c), j in zip(original, ("r", "second_r"), strict=True)]
        values = {s: t["value"] for s, t in solves.items()}
        values["project"] = project(direct, f)
        gap = max(values.values())-min(values.values())
        return dict(index=i, solves=solves, values=values, gap=gap, original_norms=norms,
                    gain=min(t["norm"] for t in solves.values())/max(norms),
                    ok=all(t["ok"] for t in solves.values()) and gap <= 1e-6)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(task, forms if args.write else forms[::-1]):
            rows.append(row)
            if len(rows)%4 == 0:
                print("Projection", len(rows), flush=True)
    if not args.write:
        rows.reverse()
    scores = check("score67.json")["rows"]
    forecasts = {t["packet"]: t for t in check("forecast67.json")["rows"]}
    data = {q["index"]: forecasts[q["packet"]] for q in scores}
    tests = {q["index"]: q for q in scores}
    require(len(data) == len(rows) == 32 and all(data[i]["diagnostic"] == v["diagnostic"]
                                                for i, v in tests.items()), "Membership")
    summary = {k: grade(rows, k, data, tests) for k in (*SIDES, "project")}
    faults = [t["index"] for t in rows if not t["ok"]]
    print("Faults", faults, "gap", max(t["gap"] for t in rows), "min gain", min(t["gain"] for t in rows),
          "replication", [v["replication"] for v in summary.values()])
    finish("verify67.json", src, args.write, rows=rows, solves=SOLVES, direct=DIRECT,
           faults=faults, summary=summary, scope="Secondary replicated scoring with three numerical estimates.")


if __name__ == "__main__":
    run(options(__doc__))

"""Grade the frozen height rules and keep reference failures, abstentions and recoveries distinct.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import fsum, sqrt
from statistics import median

from band204 import TARGETS, require
from choose188 import loan
from compare204 import LINKS
from grid204 import SIDES
from shape204 import METHODS, select

CUTS = (.01, .0001, .0001, .001, .0001, .001)
SIZES = dict(original=29, dense=46, fixed=30, shifted=46)
SRC = ("weights204.py", "grid204.py", "geometry200.py", *LINKS, "catalogue.json", "grids.json")


def reference(f, g):
    faults = []
    for side in SIDES:
        item = g[side]
        if (item["r"] != f["r" if side == "first" else "second_r"] or
                item["rank"]+1 != item["terms"] or item["residual"] > 1e-6 or item["through47"] > 1e-5):
            faults.append(side)
    gaps = {k: abs(g["first"]["primes"][k]-g["second"]["primes"][k]) for k in ("53", "59", "61")}
    return dict(faults=faults+[k for k, v in gaps.items() if v > 1e-6], gaps=gaps)


def errors(f, g, d, side):
    if d["six"] is None:
        return None
    u = g[side]["primes"]
    truth = [f[side][j-1] for j in (37, 41, 43, 47)]+[g[side]["r"], u["53"]]
    six = {k: [x-y for x, y in zip(v["raw"], truth, strict=True)] for k, v in d["six"].items()}
    eight = {k: [v["raw"][i]-u[p] for i, p in ((6, "59"), (7, "61"))]
             for k, v in dict(d["eight"], alone=d["alone"]).items()}
    return dict(six=six, eight=eight)


def measure(p, f, g, d, plan, pred):
    _, receipt = loan([q/1e6 for q in p])
    require(pred["fit"]["receipt"] == receipt and
            pred["abstained"] == (d["six"] is None) == (plan is None), "Missing values")
    delta = None
    if plan:
        require({k: v["pairs"] for k, v in d["six"].items()} == SIZES, "Placement budget")
        selected, excluded = select(plan["table"])
        require(plan["excluded"] == excluded and selected == {k: tuple(v) for k, v in plan["selected"].items()}
                == {k: tuple(v["pair"]) for k, v in d["eight"].items()}, "Design choices")
        require(pred["fit"]["wide"]["r"] == d["six"]["fixed"]["raw"][4] and
                pred["fit"]["wide"]["inferred"] == d["six"]["fixed"]["raw"][0], "Forecast mismatch")
        delta = max(abs(x-y) for x, y in zip(d["alone"]["raw"], d["eight"]["fixed"]["raw"], strict=True))
    return dict(index=f["index"], reference=reference(f, g), fixed_drift=delta,
                **{side: errors(f, g, d, side) for side in SIDES})


def summarize(rows, side):
    valid = [q for q in rows if q[side] is not None]
    n = len(rows)
    def stats(arm, k):
        norms = [abs(q[side][arm][k][-1]) if arm == "six" else max(map(abs, q[side][arm][k])) for q in valid]
        failed = [q["index"] for q, z in zip(valid, norms, strict=True) if z > .001]
        return dict(mse=fsum(z*z for z in norms)/len(norms), median=median(norms), maximum=max(norms),
                    misses=failed, passed=len(norms)-len(failed))

    six = {k: stats("six", k) for k in SIZES}
    eight = {k: stats("eight", k) for k in (*METHODS, "alone")}
    failed = [q["index"] for q in rows if not q[side] or
              any(abs(e) > cut for e, cut in zip(q[side]["six"]["fixed"], CUTS, strict=True))]
    maxima = [max(abs(t[side]["six"]["fixed"][j]) for t in valid) for j in range(6)]
    loss = eight["worst"]["mse"]
    tests = dict(fixed=not failed, shifted=six["shifted"]["passed"] == n,
                 original=2*six["original"]["passed"] < n, dense=2*six["dense"]["passed"] < n,
                 gain53=10*six["fixed"]["mse"] <= six["dense"]["mse"],
                 simultaneous=5*eight["worst"]["passed"] >= 4*n,
                 independent=4*loss <= eight["independent"]["mse"], raw=4*loss <= eight["raw"]["mse"],
                 area=loss < eight["area"]["mse"], beats_fixed=loss < eight["fixed"]["mse"])
    print(side, "six", {k: v["passed"] for k, v in six.items()},
          "eight", {k: (v["passed"], sqrt(v["mse"])) for k, v in eight.items()}, tests)
    return dict(available=len(valid), failed=failed, maxima=dict(zip(TARGETS, maxima, strict=True)),
                six=six, eight=eight, tests=tests)

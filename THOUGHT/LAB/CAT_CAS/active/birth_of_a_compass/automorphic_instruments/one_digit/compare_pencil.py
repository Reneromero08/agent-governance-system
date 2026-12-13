"""Audit every paired solution against the old and supplementary catalogues.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B compare_pencil.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter, defaultdict
from math import floor

from digitbase import finish, pins, check, options, require
from pencil192 import SOURCE, pair


def test_example():
    # A(t) = diag(t-u,t-v) * [[1,1],[1,-1]].
    from scipy.linalg import eigvals
    import numpy as np
    a = np.array([[1., 1.], [1., -1.]])
    left = np.diag([-.3, -.4])@a
    spectrum = sorted(eigvals(-left, a).real)
    require(np.allclose(spectrum, [.3, .4], rtol=0, atol=1e-15), "Two eigenvalues required")
    def sampled(t):
        x, y = (10*t-3)**2, (10*t-4)**2
        return 4*x*y/(x+y)
    require([t for t in range(-4, 5) if sampled(t-1) >= sampled(t) <= sampled(t+1)] == [0],
            "Expected one sampled minimum")


def run(write):
    src = pins("compare_pencil.py", *SOURCE, "pencil.json", "t192_catalogue.json", "x192_catalogue.json")
    test_example()
    result = check("pencil.json")
    grids = result["grids"]
    first, second = (g["accepted"] for g in grids)
    matched = pair(first, second)
    require(result["pairing"] == matched, "Pairing changed")
    found = [first[p["left"]] for p in matched["pairs"]]
    original = check("t192_catalogue.json")["forms"]
    extra = check("x192_catalogue.json")["forms"]
    reference = [dict(r=f["r"], coefficients=f["first"], index=f["index"]) for f in original+extra]
    audit = pair(found, reference)
    occupancy = defaultdict(list)
    report = []
    for p in audit["pairs"]:
        x, y = found[p["left"]], reference[p["right"]]
        q = matched["pairs"][p["left"]]
        b = second[q["right"]]
        ref = (original+extra)[p["right"]]
        second_gap = max(abs(s-t) for s, t in zip(b["coefficients"], ref["second"], strict=True))
        i = floor((x["r"]-192)*400)
        occupancy[str(i)].append(y["index"])
        report.append(dict(index=y["index"], cell=i, r=x["r"],
                           radius_gap=abs(x["r"]-y["r"]), coefficient_gap=p["coefficient_gap"],
                           second_radius_gap=abs(b["r"]-ref["second_r"]), second_coefficient_gap=second_gap))
    missed = [reference[j]["index"] for j in audit["right_unpaired"]]
    additional = [found[j]["r"] for j in audit["left_unpaired"]]
    failed = [v["index"] for v in report if v["second_radius_gap"] > 1e-6 or v["second_coefficient_gap"] > 1e-5]
    crowded = {k: v for k, v in occupancy.items() if len(v) > 1}
    summary = []
    for g in grids:
        counts = Counter(i["action"] for i in g["proposals"])
        summary.append(dict(tested=g["tested"], finite=g["finite"], proposals=len(g["proposals"]),
                            decisions=counts))
    maxima = {k: max((q[k] for q in report), default=None)
              for k in ("radius_gap", "coefficient_gap", "second_radius_gap", "second_coefficient_gap")}
    passed = len(found) == len(reference) == len(report) == 30 and not failed
    print("Grids", summary)
    print(len(report), "matched. Missed", missed, "extra", additional, "failed", failed)
    print("Crowded", crowded, "maxima", maxima)
    finish("pencil_comparison.json", src, write, registered=len(original), supplementary=len(extra),
           grid_counts=summary, comparison=audit, rows=report, omissions=missed, additional=additional,
           second_failures=failed, crowded_cells=crowded, occupied=len(occupancy), maxima=maxima, passed=passed,
           scope="Same band and same grids. Independent proposal method and a retrospective test.")


if __name__ == "__main__":
    run(options(__doc__).write)

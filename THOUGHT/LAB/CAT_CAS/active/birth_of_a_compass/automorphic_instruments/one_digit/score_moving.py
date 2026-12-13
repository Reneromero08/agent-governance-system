"""Check operation counts, changes from full width, prime errors and withheld zeros.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score_moving.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from band192 import require
from digitbase import check, finish, options, pins
from moving192 import LINKS, COUNT, KERNEL
from append192 import joined
from audit192 import gates, wave_score
from counts192 import audit
from exchange188 import align
from grade188 import old
from loss188 import dec, describe


def work(rows):
    costs = [r["cost"] for r in rows]
    fixed = COUNT*KERNEL.size
    # 745 quarter-spaced trial points from 8 through 194. The moving
    # window has 609 samples at 8 and 3585 at 194, in steps of four.
    expected = COUNT*(609+3585)*9//2
    for t in costs:
        require(t["initial"] == expected and t["fixed_initial"] == fixed, "Lattice count")
        require(t["calls"] > COUNT and t["fixed_work"] == t["calls"]*KERNEL.size, "Full charge")
        require(0 < expected < t["work"] <= t["fixed_work"] and t["minimum_norm"] > 0, "Evaluation")
    total = {k: sum(t[k] for t in costs) for k in ("initial", "fixed_initial", "work", "fixed_work", "calls")}
    return dict(**total, max_mass=max(t["mass"] for t in costs),
                minimum_norm=min(t["minimum_norm"] for t in costs),
                saved_initial=1-total["initial"]/total["fixed_initial"],
                saved_overall=1-total["work"]/total["fixed_work"])


def run(write):
    names = ("catalogue", "waves", "predictions", "direct", "public")
    src = pins(*LINKS, "score_moving.py", "append192.py", "compare190.py", "counts192.py",
               "exchange188.py", "audit192.py", "grade188.py", "forecast190.py", "loss188.py",
               "../node_guard/check_guard.py", "../node_guard/score_guard.py", "../hidden_47/score.py",
               "../hidden_47/nodes47.py", "../hidden_41/audit41.py",
               "moving_matches.json", "moving_predictions.json", "moving_fourths.json",
               *(p+k+".json" for p in ("t192_", "x192_") for k in names))
    rows = check("moving_predictions.json")["rows"]
    pairs = check("moving_matches.json")["matches"]
    fourths = check("moving_fourths.json")["rows"]
    catalogue, waves, baseline, direct, public = [joined(k+".json") for k in names]
    refs, health = gates(catalogue, direct, waves["forms"])
    forms = align(catalogue["forms"], public["packets"])
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41,43,47)]) for f in forms]
    n = len(rows)
    require(n == len(targets) == len(baseline["ids"]), "Incomplete panel")
    cost = work(rows)
    wide = [baseline["outcomes"][j["wide"]]["fit"]["wide"] for j in baseline["ids"]]
    moving = [v["fit"]["wide"] for v in rows]
    delta = {k: max(abs(dec(a[k])-dec(b[k])) for a, b in zip(wide, moving, strict=True))
             for k in ("r", "defect")}
    for j, p in enumerate((41, 43, 47)):
        delta[str(p)] = max(abs(dec(a["raw"][j])-dec(b["raw"][j])) for a, b in zip(wide, moving, strict=True))
    delta = {k: float(v) for k, v in delta.items()}
    weights = old.fields(targets, [w["raw"] for w in moving], ("x41", "x43", "x47"))
    x47 = describe([dec(w["raw"][2])-t["values"][2] for w, t in zip(moving, targets, strict=True)])
    verified = audit(rows, fourths)
    nodes = wave_score("moving", rows, [v["roots"] for v in fourths], pairs, waves["forms"],
                       targets, refs, weights["missed"])
    tests = dict(work=cost["saved_initial"] >= .35, raw=weights["joint"] == n,
                 tight=x47["passed"] == n, total=nodes["end_to_end"] == n)
    print("work", cost, "delta", delta)
    print("nodes", nodes, "x47", x47, "criteria", tests)
    finish("moving_results.json", src, write, n=n, cost=cost, maximum_difference=delta,
           checks=health, audit=verified, weights=weights, loss47=x47, nodes=nodes, tests=tests,
           passed=not health["faults"] and all(tests.values()),
           status="Reconstruction on a known panel. Same trial points for the work denominator.")


if __name__ == "__main__":
    run(options(__doc__).write)

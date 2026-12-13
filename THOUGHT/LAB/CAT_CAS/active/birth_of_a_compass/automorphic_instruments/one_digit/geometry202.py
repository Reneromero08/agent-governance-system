"""Compare monitor corrections with observed errors on both grids and charge every search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B geometry202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import fsum
from unittest.mock import patch

from band202 import CEILING, COUNT, TARGETS, WIDTH, check, finish, options, pins, require
from choose188 import loan
from forecast202 import LINKS, alarms
import geometry200 as previous
from monitor202 import METHODS
from score198 import align

LIMITS = dict(zip(TARGETS, (.01, .0001, .0001, .001, .0001), strict=True))


def truth(f, side):
    return [f[side][j-1] for j in (37, 41, 43, 47)]+[f["r" if side == "first" else "second_r"]]


def errors(v, f, side):
    return {k: a-b for k, a, b in zip(TARGETS, v, truth(f, side), strict=True)}


def score(rows, side):
    cases = [q for q in rows if q["estimates"]]
    def get(q, m, k="47"):
        return q["estimates"][side][m][k]

    stats = {m: {k: previous.summary([get(q, m, k) for q in cases]) for k in TARGETS}
             for m in METHODS}
    wrong = [q["index"] for q in rows if not q["estimates"] or
             any(abs(get(q, "full", k)) > lim for k, lim in LIMITS.items())]
    loss = {m: stats[m]["47"]["mse"] for m in METHODS}
    better = [q["index"] for q in cases if abs(get(q, "monitor")) < abs(get(q, "outer"))]
    reverse = [q["index"] for q in cases if abs(get(q, "reverse")) < abs(get(q, "outer"))]
    cross = fsum(get(q, "outer")*q["shift"] for q in cases)
    energy = fsum(q["shift"]**2 for q in cases)
    return dict(stats=stats, failed=wrong, monitor_wins=better, reverse_wins=reverse,
                gain=1-loss["monitor"]/loss["outer"], empirical_slope=cross/energy,
                tests=dict(full_all=not wrong, monitor=4*loss["monitor"] <= 3*loss["outer"],
                           reverse=loss["reverse"] > loss["outer"], full=loss["full"] < loss["monitor"]))


def evaluate(p, form, detail, i, bank):
    x, receipt = loan([q/1e6 for q in p])
    attempts = detail["attempts"]
    require(len(attempts) == 1+bool(attempts[0]["alarms"]), "Retry count")
    costs, snapshots = [], []
    r = form["second_r"]
    for j, t in enumerate(attempts):
        fit = t["fit"]
        w = fit["wide"]
        require(t["alarms"] == alarms(t) and fit["receipt"] == receipt
                and fit["spacing"] == (.01 if j else .02), "Search decision")
        costs.append(previous.bill({20}, {"20": w}, [t], 1))
        snapshots.append(dict(alarms=t["alarms"], r=w["r"]-r, w=w["inferred"]-form["second"][36]))
    d = detail["estimates"]
    require((d is None) == bool(attempts[-1]["alarms"]), "Incorrect abstention")
    for arm in ("anchor", "full"):
        wave = bank["rows"][arm][i]
        require(wave["abstained"] == (d is None) and wave["fit"]["receipt"] == receipt, "Wave input")
        if d:
            answer = [w["inferred"], w["r"]] if arm == "anchor" else d["values"]["full"]
            fit = wave["fit"]["wide"]
            require(fit["r"] == answer[-1] and fit["inferred"] == answer[0], "Different solution")
    estimates = {s: {m: errors(d["values"][m], form, s) for m in METHODS}
                 for s in ("first", "second")} if d else None
    return dict(index=form["index"], attempts=snapshots, cost=previous.add(costs), estimates=estimates,
                shift=d["shift"][3] if d else None)


def run(write):
    src = pins("geometry202.py", "geometry200.py", "exact202.py", *LINKS, "catalogue.json",
               "predictions.json", "eleven.json", "exact.json")
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    bank = check("predictions.json")
    require(tuple(bank["targets"]) == TARGETS, "Incorrect target order")
    with patch.multiple(previous, WIDTH=WIDTH, COUNT=COUNT, CEILING=CEILING):
        rows = [evaluate(p, f, d, i, bank)
                for i, (p, f, d) in enumerate(zip(packets, forms, bank["details"], strict=True))]
    valid = [i for i, q in enumerate(rows) if q["estimates"]]
    exact = check("exact.json")
    require(valid == [x["packet"] for x in exact["rows"]], "Projection coverage")
    models = [bank["details"][i]["estimates"]["model"] for i in valid]
    diagnostics = {k: max(t[k] for t in models) for k in ("leakage", "pythagoras")}
    diagnostics["distortion"] = max(max(t["distortion"]) for t in models)
    results = {s: score(rows, s) for s in ("first", "second")}
    costs = previous.add([q["cost"] for q in rows])
    costs.update(outer_pairs=17*len(valid), inner_pairs=12*len(valid))
    avg = {k: fsum(t["risks"][k][3] for t in models)/len(models) for k in METHODS}
    print({k: (v["gain"], v["tests"]) for k, v in results.items()}, diagnostics)
    finish("geometry.json", src, write, rows=rows, costs=costs, results=results,
           risks47=avg, predicted_gain=1-avg["monitor"]/avg["outer"], diagnostics=diagnostics,
           abstained=[q["index"] for q in rows if not q["estimates"]])


if __name__ == "__main__":
    run(options(__doc__).write)

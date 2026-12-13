"""Audit all admitted states, reference quality, resource costs and blind trust calls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from math import fsum

from band206 import TARGETS, check, finish, options, pins, require
from cost206 import account
from forecast206 import SITES, TEN
from grids206 import PRIMES, PROJECT, SIDES, SOLVES, SRC
from measure206 import measure, stats, summarize
from pairbox206 import intervals
from score198 import align
from weights204 import CUTS

SOURCES = ("grade206.py", "measure206.py", "cost206.py", "geometry200.py", "weights204.py",
           "score198.py", "grids.json", *SRC)
SIDES3 = (*SIDES, "project")


def health(form, grid):
    faults = []
    for s, rule in zip(SIDES, SOLVES, strict=True):
        q = grid[s]
        if (q["r"] != form["r" if s == "first" else "second_r"] or
                q["rank"]+1 != q["terms"] or q["terms"] != rule[1]
                or q["residual"] > 1e-6 or q["through47"] > 1e-5):
            faults.append(s)
    require(set(grid["project"]) == set(PROJECT), "Missing projections")
    gaps = {}
    for p in PRIMES:
        v = [grid[side]["primes"][p] for side in SIDES]
        if p in PROJECT:
            v.append(grid["project"][p])
        gaps[p] = max(v)-min(v)
        if gaps[p] > 1e-6:
            faults.append(p)
    return dict(gaps=gaps, faults=faults)


def earlier(est, form, grid, s):
    ref = [form[s][j-1] for j in (37, 41, 43, 47)]+[grid[s]["r"], grid[s]["primes"]["53"]]
    errs = [v-w for v, w in zip(est["six"]["raw"], ref, strict=True)]
    t = est["first"]
    results = {k: [x-grid[s]["primes"][p] for x, p in zip(t[k]["fit"]["raw"][6:8], ("59", "61"), strict=True)]
               for k in ("A", "B")}
    for k in ("unit", "primary"):
        rule = min(("A", "B"), key=lambda j: t["budgets"][j]["risk"][k])
        require(rule == t["chosen"][k], "Rule drift")
        results[k] = results[rule]
    return dict(six=errs, provenances=t["chosen"], estimates=results)


def one(i, form, grid, details, pred):
    idx = form["index"]
    q = dict(index=idx, packet=i, reference=health(form, grid), higher=None, earlier=None)
    v = details["estimates"]
    require((v is None) == pred["abstained"], "Changed abstention")
    if not v:
        return q
    a = v["six"]
    require(a["pairs"] == 30 and pred["fit"]["wide"] == dict(r=a["raw"][4], inferred=a["raw"][0]),
            "Wave used a different anchor")
    d = v["second"]
    require(d["A"]["pairs"] == 34 and d["B"]["pairs"] == v["ten"]["pairs"] == 35 and
            d["intervals"] == intervals(d), "Wrong pair count or interval")
    q["earlier"] = {s: earlier(v, form, grid, s) for s in SIDES}
    q["higher"] = {s: measure(v, grid[s]["primes"] if s in SIDES else grid[s]) for s in SIDES3}
    return q


def old_score(rows, side):
    valid = [(t["index"], t["earlier"][side]) for t in rows if t["earlier"] is not None]
    missing = [q["index"] for q in rows if not q["earlier"]]
    failed = missing+[i for i, q in valid if any(abs(v) > cut for v, cut in zip(q["six"], CUTS, strict=True))]
    maxima = {k: max(abs(q["six"][j]) for i, q in valid) for j, k in enumerate(TARGETS)}
    def reading(q, key):
        return max(map(abs, q["estimates"][key]))
    results = {k: stats([(i, reading(q, k)) for i, q in valid]+[(i, None) for i in missing])
               for k in ("A", "B", "unit", "primary")}
    changed = [(i, q) for i, q in valid if q["provenances"]["unit"] != q["provenances"]["primary"]]
    lost = [i for i, q in changed if reading(q, "primary") > reading(q, "unit")]
    sums = {k: fsum(reading(q, k)**2 for i, q in changed) for k in ("primary", "unit")}
    control = results["A"]
    return dict(maxima=maxima, six_failed=sorted(failed), pairs=results, switched=[i for i, q in changed],
                lost=lost, sum_squared=sums, pair_failed=sorted(control["over_thousandth"]+control["missing"]),
                tests=dict(six=not failed, pair=control["tight"] == len(rows),
                           reduced=sums["primary"] < sums["unit"] if changed else None))


def run(write):
    src = pins(*SOURCES)
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    bank, grid = check("predictions.json"), check("grids.json")
    require(grid["solves"] == json.loads(json.dumps(SOLVES)) and
            grid["projection"] == json.loads(json.dumps(PROJECT)) and tuple(bank["targets"]) == TEN and
            tuple(bank["sites"]) == SITES, "Reference or instrument settings")
    refs = {t["index"]: t for t in grid["rows"]}
    require(len(refs) == len(grid["rows"]) == len(forms), "Reference coverage")
    preds = bank["rows"]["fixed"]
    cost = account(check("search.json"), packets, preds)
    rows = [one(i, f, refs[f["index"]], details, pred) for i, (f, details, pred)
            in enumerate(zip(forms, bank["details"], preds, strict=True))]
    faults = [q["index"] for q in rows if q["reference"]["faults"]]
    summary = {k: summarize(rows, k) for k in SIDES3}
    previous = {k: old_score(rows, k) for k in SIDES}
    print("Reference faults", faults, "costs", cost["total"])
    for k, group in summary.items():
        print(k, "67 .001", {key: v["tight"] for key, v in group["at67"].items()},
              "71 .10", {key: v["passed"] for key, v in group["at71"].items()},
              "failed tests", [name for name, ok in group["tests"].items() if not ok])
    print("Earlier", previous["second"]["tests"], "primary", summary["second"]["calls"]["primary"])
    finish("geometry.json", src, write, rows=rows, cost=cost, faults=faults,
           summary=summary, earlier=previous, scope="Thresholds over all admissions, losses on common outputs. "
           "Reference failures take precedence over all comparisons.")


if __name__ == "__main__":
    run(options(__doc__).write)

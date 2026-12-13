"""Check both four-reading designs, the fifth prediction and the withheld prime coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_four208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import json
from statistics import median

from band208 import check, finish, options, pins, require
from four208 import EARLY, LATE, SCHEDULE, prepare
from four_box208 import TARGETS, estimate, fifth, unpack
from gauge208 import assess, compare, summary
from grade206 import SIDES3
from grid_four208 import NEW, PROJECTIONS, SRC, SYSTEM
from score198 import align

SOURCES = ("check_four208.py", *SRC, "gauge208.py", "grade206.py", "score198.py",
           "next.json", "high.json", "judge.json")


def canonical(data):
    return json.loads(json.dumps(data))


def reference(f, prior, now):
    t = now["solve"]
    faults = []
    if (t["r"] != f["second_r"] or t["rank"]+1 != t["terms"] or t["terms"] != SYSTEM[1]
            or t["residual"] > 1e-6 or t["through47"] > 1e-5):
        faults.append("system")
    h = now["projections"]
    refs = dict(first=dict(prior["first"]["primes"], **h["first"]),
                second=dict(prior["second"]["primes"], **t["primes"]),
                project=dict(prior["project"], **h["second"]))
    require(tuple(refs) == SIDES3, "Reference labels")
    gaps = {}
    for k in NEW:
        z = [r[k] for r in refs.values()]
        gaps[k] = max(z)-min(z)
        if gaps[k] > 1e-6:
            faults.append(k)
    return refs, gaps, faults


def evaluate():
    old = check("judge.json")
    grid = check("next.json")
    require(grid["system"] == canonical(SYSTEM) and grid["projections"] == canonical(PROJECTIONS),
            "New grid settings")
    prior = {t["index"]: t for t in check("high.json")["rows"]}
    new = {t["index"]: t for t in grid["rows"]}
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    require(len(grid["rows"]) == len(new) == len(prior) == len(forms), "Missing reference")
    bank = check("four.json")
    require(tuple(bank["early"]) == EARLY and tuple(bank["late"]) == LATE and
            tuple(bank["schedule"]) == SCHEDULE, "Registration drift")
    _, cells = prepare()
    rows = []
    for f, c, b, z, prev in zip(forms, cells, bank["rows"], check("fifth.json")["rows"], old["rows"], strict=True):
        i = f["index"]
        require(i == prev["index"], "Wrong packet")
        refs, gaps, faults = reference(f, prior[i], new[i])
        scores = {}
        row = dict(index=i, scores=scores, faults=faults+prev["faults"], gaps=gaps, held=None)
        for name, group in (("early", EARLY), ("late", LATE)):
            fit, bounds = estimate([unpack(b["fits"][str(j)], c) for j in group])
            require(fit == b[name], "Fit changed")
            if name == "late":
                t = fifth(unpack(z["reading"], c), fit, bounds)
                require(t == z["test"], "Fifth estimate changed")
                row["held"] = t
            if not fit:
                continue
            for k, v in fit.items():
                scores[name+"_"+k] = assess(v["point"], k, refs, v["radius"])
                if name == "late":
                    scores["raw_"+k] = assess(v["raw"], k, refs)
                    if k in ("89", "97"):
                        scores["pair_"+k] = prev["scores"]["repair_"+k]
        if t and t["next107"]:
            g = t["next107"]
            scores["next_107"] = assess(g["point"], "107", refs, g["radius"])
            row["sign107"] = all(Q(g["point"])*Q(r["107"]) > 0 for r in refs.values())
        rows.append(row)
    return rows


def report(rows):
    n = len(rows)
    keys = [name+"_"+str(p) for name in ("early", "late", "raw") for p in TARGETS]
    results = {k: summary(rows, k) for k in (*keys, "next_107")}
    ratios, reduced = {}, {}
    for p in map(str, TARGETS):
        for k in ("early", "raw", "pair") if p in ("89", "97") else ("early", "raw"):
            ratios[p+"_"+k] = compare(rows, "late_"+p, k+"_"+p)
        reduced[p] = sum("late_"+p in r["scores"] and "early_"+p in r["scores"] and
                         r["scores"]["late_"+p]["radius"] < r["scores"]["early_"+p]["radius"] for r in rows)
    held = [r["held"] for r in rows if r["held"]]
    def loss(key):
        return sum((Q(v[key])**2 for v in held), Q(0))
    def ratio(key):
        return float(loss("residual")/loss(key)) if loss(key) else None
    prediction = dict(available=len(held), covered=sum(t["inside"] for t in held),
                      halved=sum(t["halved"] for t in held),
                      ratios={k: ratio(k) for k in ("omitted", "reverse")},
                      median_factor=median(float(Q(v["shared"])/Q(v["separate"])) for v in held)
                      if held else None,
                      failures=sorted(r["index"] for r in rows if not r["held"] or not r["held"]["inside"]))
    faults = sorted(r["index"] for r in rows if r["faults"])
    joint = sorted(r["index"] for r in rows if any(
        cut not in r["scores"].get("late_"+k, {}).get("within", [])
        for k, cut in (("89", "tight"), ("97", "tight"), ("101", "standard"), ("103", "loose"))))
    tests = dict(reference=not faults, prime89=results["late_89"]["passed"]["tight"] == n,
                 prime97=results["late_97"]["passed"]["tight"] == n,
                 prime101=results["late_101"]["passed"]["standard"] == n,
                 prime103=results["late_103"]["passed"]["loose"] == n and
                 2*results["late_103"]["passed"]["standard"] >= n,
                 shrinks=all(reduced[k] == n for k in ("101", "103")),
                 beats=all(ratios[k+"_"+b]["n"] and all(t is not None and t < 1
                           for t in ratios[k+"_"+b]["ratio"].values())
                           for k in ("101", "103") for b in ("early", "raw")),
                 coverage=all(results["late_"+k]["n"] == n and not results["late_"+k]["raw_outside"]
                              for k in ("101", "103")),
                 held=prediction["covered"] == n and 10*prediction["halved"] >= 9*n,
                 better_held=all(v is not None and v < 1 for v in prediction["ratios"].values()))
    failed = sorted(set(joint+faults))
    return dict(metrics=results, comparisons=ratios, reduced=reduced, held=prediction, faults=faults,
                gaps={k: max(r["gaps"][k] for r in rows) for k in NEW}, tests=tests,
                joint=dict(passed=n-len(failed), failed=failed), sign107=sum(r.get("sign107", False) for r in rows))


def run(write):
    src = pins(*SOURCES)
    rows = evaluate()
    result = report(rows)
    print(result["tests"], result["faults"], result["joint"], result["held"])
    for k, v in result["metrics"].items():
        print(k, v["passed"], v["maxima"], len(v.get("raw_outside", [])))
    finish("checked.json", src, write, rows=rows, **result,
           scope="New targets on the same packets. All thresholds count every admission. Faults preclude "
           "accuracy claims. A withheld response is a consistency test on a nested design.")


if __name__ == "__main__":
    run(options(__doc__).write)

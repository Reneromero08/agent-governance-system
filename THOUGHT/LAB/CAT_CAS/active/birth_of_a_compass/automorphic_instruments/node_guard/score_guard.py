"""Grade the registered tests after the proof audit and independent forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from importlib.util import module_from_spec, spec_from_file_location
from statistics import mean

from guardbase import ARMS, HERE, P, check, finish, options, pins, require

spec = spec_from_file_location("legacy47", HERE.parent/"hidden_47/score.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)

INPUTS = (*old.INPUTS, "triples", "audit")


def counting(rows, audit, targets):
    result = {}
    for method in ("local", "global"):
        screens = [s["certificates"][method]["screen"] for s in rows]
        counts = [r["count"] for r in screens]
        require(counts == [sum(a["cell_counts"]) for a in audit["rows"]], "Audit mismatch")
        cost = [s["samples"] for s in screens]
        result[method] = dict(screen=sum(cost), mean=mean(cost), minimum=min(cost),
                              maximum=max(cost), zeros=sum(counts),
                              unresolved=sum(s["unresolved"] for s in screens))
    require(result["local"]["zeros"] == audit["summary"]["zeros"], "Count mismatch")
    hidden = []
    for row, t, v in zip(rows, targets, audit["rows"], strict=True):
        screen = row["certificates"]["local"]["screen"]
        if screen["coarse"] != screen["count"]:
            hidden.append(dict(index=t["index"], before=screen["coarse"], after=screen["count"],
                               multiple=[j for j, n in enumerate(v["cell_counts"]) if n >= 2]))
    result.update(coarse=sum(row["certificates"]["local"]["screen"]["coarse"] for row in rows),
                  hidden=hidden, extras=[sum(s["extra"][j] for s in rows) for j in (0, 1)])
    return result


def sensitivity(truth, fits, forms, grid, refs, forecasts):
    from decimal import Decimal
    labels = {s["index"]:s["first"]["value"] for s in grid}
    alternate = {}
    for s in forms:
        i = s["index"]
        alternate[i] = dict(index=i, values=tuple(old.number(x) for x in
                            (s["first"][40], s["first"][42], labels[i])))
    check_a = old.fields([alternate[t["index"]] for t in truth], [f["raw"] for f in fits],
                         ("x41", "x43", "x47"))
    difficult = max(forms, key=lambda s: s["hecke"])
    i = difficult["index"]
    j = next(j for j, t in enumerate(truth) if t["index"] == i)
    err = [[float(abs(old.number(x)-v)) for x, v in zip(fits[j]["raw"], src["values"], strict=True)]
           for src in (alternate[i], truth[j])]
    z = forecasts[j]["roots"]["local"]
    return dict(grade_against_first=check_a, max_hecke=dict(index=i, r=difficult["r"],
                residual=difficult["hecke"], errors=err, fourth=(
                    str(abs(Decimal(str(z[3]))-refs[i][3])) if len(z)==4 else None)))


def main(write):
    src = pins("score_guard.py", "../hidden_47/score.py", "../hidden_47/nodes47.py",
               "../hidden_41/audit41.py", "../hidden_41/nodes41.py",
               "../hardening/strict_match.py", *(f+".json" for f in INPUTS))
    forecasts, decisions, prefixes, fits, waves, direct, labels, candidates, triples, audit = [
        check(f+".json") for f in INPUTS]
    rows, known = fits["rows"], prefixes["packets"]
    n = len(rows)
    require(10 <= n == len(known) == len(triples["rows"]) == len(forecasts["rows"]) and
            tuple(prefixes["primes"]) == P, "Population")
    forms, wave, grid = candidates["forms"], waves["forms"], labels["forms"]
    refs, health = old.gates(forms, direct["forms"], wave, grid)
    truth = old.align(forms, grid, known)
    dr = old.stats([abs(old.number(row["r"])-t["r"]) for row, t in zip(rows, truth, strict=True)])
    flags = [t["index"] for t, r in zip(truth, rows, strict=True) if max(r["train"], r["held"]) > 1e-6]
    require(all(r["receipt"]["before"] == r["receipt"]["after"] for r in rows), "Prime tape")
    weight = old.fields(truth, [r["raw"] for r in rows], ("x41", "x43", "x47"))
    nodes = {}
    for arm in ARMS:
        totals, _ = old.grade_nodes([r["roots"][arm] for r in triples["rows"]],
            decisions["matches"][arm], [v["roots"][arm] for v in forecasts["rows"]],
            wave, truth, refs, weight["missed"])
        nodes[arm] = totals
        print(arm, totals["correct"], totals["fourth_03"], totals["fourth_001"], totals["maximum"])
    counts = counting(triples["rows"], audit, truth)
    sensitive = sensitivity(truth, rows, forms, grid, refs, forecasts["rows"])
    tests = dict(certified=all(counts[a]["unresolved"] == 0 for a in ("local", "global")),
                 coarse=counts["coarse"] < counts["local"]["zeros"],
                 saving=counts["local"]["screen"] < counts["global"]["screen"],
                 sample_budget=counts["local"]["mean"] < 384, hidden_weights=20*weight["joint"] >= 19*n,
                 identity=nodes["local"]["both_03"] == n, fourth=20*nodes["local"]["fourth_001"] >= 19*n)
    print("checks", health, "flags", flags, "radius", dr)
    print("weights", weight)
    print("tests", tests, "sensitive", sensitive["max_hecke"])
    finish("results.json", src, write, n=n, checks=health, flags=flags, radius=dr, weights=weight,
           counts=counts, nodes=nodes, sensitivity=sensitive, criteria=tests,
           passed=not health["faults"] and all(tests.values()))


if __name__ == "__main__":
    main(options(__doc__).write)

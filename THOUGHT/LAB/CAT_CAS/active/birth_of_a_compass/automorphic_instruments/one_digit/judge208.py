"""Score the old and repaired readers across all three reference calculations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B judge208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import json
from statistics import median
from unittest.mock import patch

from band208 import check, finish, options, pins, require
from dominance206 import one as sharp
from gauge208 import compare, scores, summary, trust
import grade206 as old
from grade208 import SRC
from grid208 import CONFIG, PROJECT, SIDES
from pairbox206 import FLOORS
from predict208 import DESIGNS, combine, offsets
from score198 import align

SOURCES = ("judge208.py", "gauge208.py", *SRC, "base.json", "high.json", "geometry.json")
COMPARISONS = (("signed_71", "original_71"), ("reverse_71", "original_71"),
               ("11_89", "10_89"), ("repair_89", "10_89"), ("repair_89", "11_89"),
               ("repair_89", "reverse_89"), ("repair_97", "raw_97"))


def canonical(t):
    return json.loads(json.dumps(t))


def table(stage, catalogue):
    grid = check(stage+".json")
    rules, primes = CONFIG[stage]
    proj = {p: PROJECT[p] for p in primes if p in PROJECT}
    require(grid["solves"] == canonical(rules) and grid["projection"] == canonical(proj),
            "Grid settings")
    values = {v["index"]: v for v in grid["rows"]}
    require(len(values) == len(grid["rows"]) == len(catalogue), "Grid coverage")
    with patch.multiple(old, SOLVES=rules, PRIMES=primes, PROJECT=proj):
        details = {f["index"]: old.health(f, values[f["index"]]) for f in catalogue}
    return values, details


def evaluate():
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    geo, bank, extra = (check(t+".json") for t in ("geometry", "predictions", "extension"))
    require(extra["designs"] == canonical(DESIGNS) and
            extra["extra"] == canonical({str(c): offsets(c) for c, _ in DESIGNS}), "Wrong design")
    a, diag1 = table("base", forms)
    b, diag2 = table("high", forms)
    rows = []
    for j, (f, p, g, v, ext) in enumerate(zip(forms, packets, geo["rows"], bank["details"],
                                              extra["rows"], strict=True)):
        i = f["index"]
        require(j == g["packet"] and i == g["index"] and g["reference"] == diag1[i],
                "Lost catalogue correspondence")
        faults = diag1[i]["faults"]+diag2[i]["faults"]
        gaps = dict(diag1[i]["gaps"], **diag2[i]["gaps"])
        row = dict(index=i, packet=j, faults=faults, gaps=gaps, scores={}, warnings=None,
                   trust=None, actual=[], sharp=None, widths=None)
        rows.append(row)
        facts = v["estimates"]
        require((facts is None) == (ext is None), "Eligibility changed")
        if not ext:
            continue
        fits = ext["fits"]
        require(set(fits) == {str(c) for c, _ in DESIGNS} and
                all(fits[str(c)]["pairs"] == 35+c for c, _ in DESIGNS), "Missing estimate")
        require(ext == combine(p, facts, fits), "Correction changed")
        refs = {s: dict(a[i][s]["primes"], **b[i][s]["primes"]) for s in SIDES}
        refs["project"] = dict(a[i]["project"], **b[i]["project"])
        results = scores(facts, ext, refs)
        for s in old.SIDES3:
            prior = g["higher"][s]
            require(prior["at67"]["A"] == results["old_67"]["error"][s], "A error changed")
        intervals = facts["second"]["intervals"]["primary"]
        if intervals["decision"] != "inconsistent" and facts["second"]["hidden71"] is not None:
            item = sharp(facts["second"], FLOORS["primary"], "primary")
            row["sharp"] = dict(sharp=item["sharp"], same=item["same"])
        d = ext["repair"]
        row.update(scores=results, trust=ext["trust"],
                   warnings={k: d[k] for k in ("valid", "reject_shared", "reject_separate", "shrinks")},
                   actual=sorted({g["higher"][s]["actual"] for s in old.SIDES3}))
        if d["valid"]:
            row["widths"] = [float(Q(u)/Q(t)) for u, t in zip(d["radii"], d["independent"], strict=True)]
    return rows


def report(rows):
    n = len(rows)
    forecasts = {name: trust(rows, name) for name in ("before", "fixed", "sequential", "intersection")}
    warn = {k: sorted(v["index"] for v in rows if v["warnings"] and v["warnings"][k])
            for k in ("valid", "reject_shared", "reject_separate", "shrinks")}
    metrics = {a: summary(rows, a) for a in sorted(set().union(*(v["scores"] for v in rows)))}
    comparisons = {a+"/"+b: compare(rows, a, b) for a, b in COMPARISONS}
    width = [v["widths"] for v in rows if v["widths"]]
    gaps = {p: max(v["gaps"][p] for v in rows) for p in rows[0]["gaps"]}
    bad = sorted(v["index"] for v in rows if v["faults"])
    def less(name, threshold=1):
        z = comparisons[name]
        return z["n"] > 0 and all(t is not None and t < threshold for t in z["ratio"].values())
    def more(name):
        z = comparisons[name]
        return z["n"] > 0 and all(t is not None and t > 1 for t in z["ratio"].values())
    def passes(k, cut="tight"):
        return metrics[k]["passed"][cut] if k in metrics else 0
    def all_good(keys):
        return all(passes(k) == n for k in keys)
    def robust(name):
        return name in metrics and len(metrics[name]["classes"]["inside"]) == n
    before, seq = forecasts["before"], forecasts["sequential"]
    signed = comparisons["signed_71/original_71"]
    tests = dict(reference=not bad, initial_miss=bool(set(before["groups"]["miss"])-set(before["wrong"])),
                 no_false_initial=not before["wrong"] and not before["groups"]["inconsistent"],
                 midpoint=all(v["sharp"] and all(v["sharp"].values()) for v in rows),
                 sequential=10*seq["decisions"] >= 9*n and not seq["wrong"] and
                 not seq["groups"]["inconsistent"],
                 signed=signed["n"] > 0 and all(t is not None and t <= .25 for t in signed["ratio"].values()),
                 reversal=more("reverse_71/original_71"), three=all_good(("3_67", "3_71", "3_73")),
                 six=all_good(("6_67", "6_71", "6_73", "6_79")), eight=passes("8_83") == n,
                 shrink=10*len(warn["shrinks"]) >= 9*n, deteriorate=more("11_89/10_89"),
                 reject=5*len(warn["reject_shared"]) >= 4*n, recover89=passes("repair_89") == n,
                 recover97=passes("repair_97", "loose") == n and 5*passes("repair_97", "standard") >= 4*n,
                 beats89=all(less("repair_89/"+k) for k in ("10_89", "11_89", "reverse_89")),
                 beats97=less("repair_97/raw_97"), covered89=robust("repair_89"), covered97=robust("repair_97"))
    return dict(metrics=metrics, comparisons=comparisons, forecasts=forecasts, tests=tests, warnings=warn,
                median_radius_ratios=[median(v[j] for v in width) for j in range(2)] if width else None,
                gaps=gaps, faults=bad)


def run(write):
    src = pins(*SOURCES)
    rows = evaluate()
    results = report(rows)
    print("Tests", results["tests"], "reference faults", results["faults"])
    for k in ("10_89", "11_89", "repair_89", "repair_97", "raw_97"):
        if k in results["metrics"]:
            t = results["metrics"][k]
            print(k, t["maxima"], t["passed"], "outside", len(t.get("raw_outside", [])))
    finish("judge.json", src, write, rows=rows, **results,
           scope="All numerical references checked per claim. Report unresolved claims separately. "
           "Prior registrations take precedence over descriptive diagnostics and faulty grids preclude claims.")


if __name__ == "__main__":
    run(options(__doc__).write)

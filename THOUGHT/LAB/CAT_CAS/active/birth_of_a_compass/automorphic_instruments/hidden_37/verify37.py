"""Audit assignments, answers and thresholds from decimal records without model imports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify37.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANDS = {"140_150": 112, "150_160": 122, "160_170": 126, "170_178": 109, "178_180": 28}
P = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
INF = D("Infinity")


def demand(test, detail):
    if not test:
        raise ValueError(detail)


def read(name, directory=HERE):
    obj = json.loads((directory/(name+".json")).read_bytes(), parse_float=D)
    if directory == HERE:
        for file, pin in obj["sources"].items():
            demand(sha256((HERE/file).read_bytes()).hexdigest() == pin, file)
    return obj


def ordered(row, n):
    return len(row) == n and row[0] > 0 and all(a < b for a, b in zip(row, row[1:]))


def winner(row):
    best = min(row)
    if best <= D(".03") and row.count(best) == 1:
        return row.index(best)
    return None


def audit_nodes(nodes, forecasts, wave, refs, labels, passed):
    def distance(x, y):
        if not ordered(x, 3) or not ordered(y, 3):
            return INF
        return max(abs(i-j) for i, j in zip(x, y, strict=True))
    costs = [[distance(z[:3], w["first_three"]) for w in wave] for z in forecasts]
    back = [winner(row) for row in zip(*costs, strict=True)]
    selected = {j: wave[i]["index"] for j, row in enumerate(costs)
                if (i := winner(row)) is not None and back[i] == j}
    good = {j for j, i in selected.items() if labels[j] == i}
    fourth = {j: abs(z[3]-refs[labels[j]]) for j, z in enumerate(forecasts) if ordered(z, 4)}
    hit = {j for j, e in fourth.items() if e <= D(".03")}
    actual = [len(good), len(selected)-len(good), len(labels)-len(selected),
              len(hit), len(hit & good), len(hit & good & passed)]
    expected = [nodes[k] for k in ("correct", "wrong", "abstain", "fourth", "both", "all_three")]
    demand(actual == expected and max(fourth.values()) == D(nodes["fourth_max"]), "Node grade")


def audit_weights(stats, values, truth, labels):
    errors = [abs(a-b) for a, b in zip(values, truth, strict=True)]
    hits = {j for j, err in enumerate(errors) if err <= D(".01")}
    demand(len(hits) == stats["within_01"] and
           [i for j, i in enumerate(labels) if j not in hits] == stats["missed"], "Weight hits")
    demand(abs(sum(errors)/len(errors)-stats["mean"]) < D("1e-14")
           and abs(max(errors)-stats["maximum"]) < D("1e-14")
           and sum(a*b > 0 for a, b in zip(values, truth, strict=True)) == stats["signs"]
           and sum(abs(v) == 2 for v in values) == stats["clipped"], "Weight errors")
    return hits


def verify():
    short = read("prefixes")
    demand(short["primes"] == P, "Prime labels")
    tables = {name: read(name)["panels"] for name in ("fits", "forecasts", "answers",
              "endpoints", "endpoint_fourths", "results", "combined")}
    disjoint = set()
    for key, n in BANDS.items():
        fresh = key == "178_180"
        folder = HERE if fresh else HERE.parent/("spectral_"+key)
        wave = read("waves", folder)["forms"]
        direct = read("references", folder)["forms"]
        refs = {r["index"]: D(r["searches"][1]["zeros"][3]) for r in direct}
        demand(all(max(abs(D(u)-D(v)) for u, v in zip(
            z["searches"][0]["zeros"], z["searches"][1]["zeros"], strict=True))
            <= D(".000001") for z in direct), "Two meshes")
        if fresh:
            forms = read("candidates")["forms"]
            keys = {tuple(f'{row["first"][p-1]:.6f}' for p in P):
                    (row["index"], row["second"][36]) for row in forms}
            demand(all(178 <= f["r"] < 180 and max(f["first_residual"], f["second_residual"],
                       abs(f["r"]-f["second_r"])) <= D("1e-6") and
                       max(f["hecke"], f["coefficient_gap"]) <= D("1e-5") for f in forms),
                   "Candidate admission")
        else:
            forms = read("reference_inputs", folder)["forms"]
            keys = {tuple(f["coefficients"][p-1] for p in P): (f["index"], D(f["coefficients"][36]))
                    for f in forms}
            demand(disjoint.isdisjoint(refs), "Repeated form")
            disjoint.update(refs)
        labels, target = zip(*(keys[tuple(prefix)] for prefix in short["panels"][key]), strict=True)
        demand(len(labels) == len(set(labels)) == len(keys) == len(wave) == n and
               set(labels) == set(refs) == {w["index"] for w in wave}, "Labels")
        fits, forecasts, answers, changes, updates, result, combined = [v[key] for v in tables.values()]
        demand([a["index"] for a in answers["rows"]] == list(labels) and
               [a["x37"] for a in answers["rows"]] == list(target), "Wrong hidden coordinate")
        for arm, report in result["weights"].items():
            if arm == "zero":
                values = [D(0)]*n
            elif arm == "endpoint":
                values = [changes.get(str(j), f)["locations"]["p37"]["value"] for j, f in enumerate(fits)]
            else:
                values = [f["locations"][arm]["value"] for f in fits]
            hits = audit_weights(report, values, target, labels)
            if arm in result["nodes"]:
                z = ([updates.get(str(j), row["p37"]) for j, row in enumerate(forecasts)]
                     if arm == "endpoint" else [row[arm] for row in forecasts])
                audit_nodes(result["nodes"][arm], z, wave, refs, labels, hits)
        audit_nodes(result["nodes"]["measured"], [a["measured"] for a in answers["rows"]],
                    wave, refs, labels, set(range(n)))
        for arm, row in combined["arms"].items():
            values = [v["x"] if arm == "inward" else D(0) for v in combined["rows"]]
            hits = audit_weights(row["weights"], values, target, labels)
            z = [v["predictions"][arm] for v in combined["rows"]]
            audit_nodes(row["nodes"], z, wave, refs, labels, hits)
        print(key, n, "verified against independent decimal scoring")


if __name__ == "__main__":
    verify()

"""Check the reported scores from decimal readings without any experiment imports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B independent.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for ordering mistakes in reciprocal pairing and allocation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent scoring implementation, shared numerical data
"""
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = Decimal(".03")


def read(name):
    return json.loads((HERE/name).read_text(), parse_float=Decimal)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def distance(x, y):
    if len(x) < 3 or len(y) < 3:
        return Decimal("Infinity")
    return max(abs(x[k]-y[k]) for k in range(3))


def assign(wave, prime):
    # Work in catalogue labels, with no knowledge of the original random seeds.
    edges = [(distance(x, y), i, j) for i, x in wave.items() for j, y in prime.items()]
    rows, cols = {}, {}
    for value, i, j in sorted(edges):
        if value > TOL:
            break
        rows.setdefault(i, []).append((value, j))
        cols.setdefault(j, []).append((value, i))

    def best(adjacency, strict):
        return {i: v[0][1] for i, v in adjacency.items()
                if len(v) == 1 or (not strict and v[0][0] < v[1][0])}

    def join(strict):
        left, right = best(rows, strict), best(cols, strict)
        return {j: i for i, j in left.items() if right.get(j) == i}

    return join(False), join(True), min(e for e in edges if e[1] != e[2])


def run():
    result, matchfile = read("results.json"), read("matches.json")
    for name, expected in {"matches.json": result["matches_sha256"],
                           "references.json": result["reference_sha256"],
                           **matchfile["inputs"]}.items():
        check(sha256((HERE/name).read_bytes()).hexdigest() == expected, name)
    streams = read("streams.json")
    lookup = {tuple(r["coefficients"][p-1] for p in streams["primes"]): r["index"]
              for r in read("reference_inputs.json")["forms"]}
    ids = [lookup[tuple(s)] for s in streams["streams"]]
    waves = {r["index"]: r["first_three"] for r in read("waves.json")["forms"]}
    roots = {r["index"]: list(map(Decimal, r["searches"][1]["zeros"]))
             for r in read("references.json")["forms"]}
    check(len(set(ids)) == len(ids) == 126 and set(ids) == waves.keys() == roots.keys(), "Labels")
    adaptive = dict(zip(ids, read("blind.json")["rows"], strict=True))
    bank = dict(zip(ids, read("fixed.json")["rows"], strict=True))
    print("Closest reference triples", min((distance(roots[i], roots[j]), i, j,
          abs(roots[i][3]-roots[j][3])) for i, j in combinations(sorted(roots), 2)))

    def fixed(budgets):
        return {j: bank[j][str(n)]["prediction"] for j, n in budgets.items()}

    selection = {j: 10 for j in ids}
    steps = {10: 11, 11: 13, 13: 16}
    for row in result["selective_rounds"]:
        chosen, _, _ = assign(waves, fixed(selection))
        missing = sorted(set(ids)-chosen.keys())
        check(missing == row["unpaired_ids"] and sum(selection.values()) == row["cost"], "Round")
        extra = [[j, steps[selection[j]]] for j in missing if selection[j] in steps]
        check(extra == row["advances"], "Unexpected extension")
        selection.update(extra)
    check(not extra and list(selection.values()) == matchfile["selection"]["budgets"], "Purchases")

    adaptive_cost = {j: d["budget"] for j, d in adaptive.items()}
    policies = {"selective": selection, "adaptive": adaptive_cost, "same_budget_8": adaptive_cost}
    policies.update({str(n): dict.fromkeys(ids, n) for n in (9, 10, 11, 13, 16)})
    for name, budgets in policies.items():
        summary = result["summaries"][name]
        pred = ({j: d["prediction"] for j, d in adaptive.items()} if name == "adaptive"
                else fixed(budgets))
        paired, strict, closest = assign(waves, pred)
        fourth = {j for j, z in pred.items() if len(z) == 4 and abs(z[3]-roots[j][3]) <= TOL}
        check(len(fourth) == summary["true_label_fourth"] and
              sum(budgets.values()) == summary["coefficients"], name)
        for method, assigned in (("strict", strict), ("reciprocal", paired)):
            correct = {i for j, i in assigned.items() if i == j}
            good = correct & fourth
            stats = dict(correct=len(correct), wrong=len(assigned)-len(correct),
                         unpaired=len(ids)-len(assigned), end_to_end=len(good))
            check(stats == summary[method], name+" "+method)
            failures = (summary["strict_failed"] if method == "strict"
                        else [r["index"] for r in summary["failures"]])
            check(set(failures) == set(ids)-good, name+" failed IDs")
        print(name, "verified, nearest other (gap, wave ID, prime ID)", closest)


if __name__ == "__main__":
    run()

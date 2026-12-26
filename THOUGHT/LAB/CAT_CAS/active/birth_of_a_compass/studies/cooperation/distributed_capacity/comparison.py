"""Measure individual and joint contributions on the same 38 families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B comparison.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
from itertools import combinations
import json
from random import Random

from planner import HERE, check, design, infer
from validation_grid import replay as play_grid, verify as check_grid
from packing import replay as play_one, verify as check_one
from screen import compile_plan
from coordinate_cases import Loan, anonymous, bench, generate, points


def sources():
    paths = ("comparison.py", "proof.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in paths}


def restrict(table, off):
    """Keep private markers. Hide all external distinctions on disabled rows."""
    return [[old if i == p or p not in off else 4 for i, old in enumerate(row)]
            for p, row in enumerate(table)]


def audit(loan, case, reciprocal):
    sizes = (6, 6)
    edges = {(0, 1), (1, 0)} if reciprocal else {(0, 1)}
    field = "reciprocal" if reciprocal else "one_way"
    raw = generate(sizes, edges, points(sizes, "full"))
    table, names = anonymous(raw, Random(case["seed"]), loan)
    pivots = names[:2]
    rows = []
    for size in range(3):
        for on in combinations(range(2), size):
            panel = restrict(table, {p for j, p in enumerate(pivots) if j not in on})
            if size < 2:
                plan = compile_plan(panel, 1, loan)
                check(plan is not None, "Single receiver refused")
                # At most one representative per letter. If active, the six
                # ordinary letter classes exhaust all available exterior bits.
                if on:
                    p = pivots[on[0]]
                    alphabet = {panel[p][i] for i in names[2:]}
                    check(len(alphabet) == 6 and all(x.bit_count() == 1 for x in alphabet)
                          and panel[p][pivots[1-on[0]]] & ~sum(alphabet) == 0,
                          "Cannot certify maximum")
                check_one(panel, plan, 6 if size else 1, 1)
                result = play_one(panel, plan)
            else:
                plan = design(panel, infer(panel), 1, loan)
                check_grid(panel, plan)
                result = play_grid(panel, plan)
                check(result == case[field][1]["replay"], "Changed full record")
            rows.append(dict(on=on, copies=sum(plan.stock), play=result))
    none, left, right, both = (r["copies"] for r in rows)
    return dict(seed=case["seed"], edges=sorted(edges), rows=rows,
                individual=[none-left, none-right], combined=none-both,
                beyond_additive=left+right-none-both)


def evaluate():
    pinned, loan = sources(), Loan(12190500)
    cases = json.loads((HERE/"results.json").read_bytes())["contrast"]["cases"]
    trials = [audit(loan, case, flag) for flag in (False, True) for case in cases]
    counts = [[v["copies"] for v in t["rows"]] for t in trials]
    check(counts[0] == counts[1] and counts[2] == counts[3], "Naming changed optimum")
    check(pinned == sources(), "Source changed")
    total = sum(v["play"]["assignments"] for t in trials for v in t["rows"][:-1])
    return dict(sources=pinned, cases=trials, assignments_excluding_full=total,
                receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"comparison.json"), options.write)
    print(report["assignments_excluding_full"])
    for trial in report["cases"]:
        print([r["copies"] for r in trial["rows"]], trial["beyond_additive"])

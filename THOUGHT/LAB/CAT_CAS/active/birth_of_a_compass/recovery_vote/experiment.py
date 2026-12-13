"""Measure the arbitrary-budget controller on anonymous support tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from random import Random

from deploy import HERE, check, respond
from project import design as previous
from purchase import solve
from testbeds import by_columns, control, cube, independent, samples
from audit_plan import replay
from coordinate_cases import Loan, anonymous, bench, generate, points

SEED = 12200631


def sources():
    paths = ("PROTOCOL.md", "deploy.py", "purchase.py", "testbeds.py", "experiment.py",
             "../peer_projection/margin.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in paths}


def trial(table, f, loan, totals, seed=None, old=False, price=None, include=False):
    plan, stats = solve(table, f, loan)
    totals.update(stats)
    cost = sum(plan.stock)
    if old:
        comparison, _ = previous(table, f, loan)
        check(sum(comparison.stock) == cost, "Earlier price")
        totals["comparisons"] += 1
    if price is not None:
        check(cost == price, ("Independent bound", price, cost))
        totals["bounds"] += 1
    if seed is None:
        record = replay(table, plan, respond)
        totals["exhaustive"] += record["assignments"]
    else:
        record = samples(table, plan, seed)
        totals["sampled"] += record["assignments"]
    totals["plans"] += 1
    result = dict(f=f, copies=cost, screened=len(plan.screened), check=record)
    if include:
        result.update(table=table, plan=asdict(plan))
    return result


def corners(loan):
    hist, totals, examples = Counter(), Counter(), {}
    digest = sha256()
    for idx, signals in enumerate(product((4, 8, 12), repeat=6)):
        raw = cube(signals)
        table, _ = anonymous(raw, Random(SEED+idx), loan)
        extra = independent(table)
        check(by_columns(raw) == extra, "Column characterization")
        row = trial(table, 2, loan, totals, price=25+extra)
        examples.setdefault(str(extra), dict(signals=signals, **row))
        hist[str(extra)] += 1
        digest.update(bytes([*signals, row["copies"]])+bytes.fromhex(row["check"]["digest"]))
        if (idx+1) % 150 == 0:
            print("binary", idx+1, totals["exhaustive"], flush=True)
    check(sum(hist.values()) == 729, "Missing support choices")
    return dict(by_extra=dict(hist), totals=dict(totals), digest=digest.hexdigest(),
                examples=examples)


def geometry(loan):
    totals, rows = Counter(), []
    pair = {(0, 1), (1, 0)}
    # Compare the frozen projected planner on both original budgets.
    for j, panel in enumerate([
            generate((3, 3), pair, points((3, 3))),
            generate((3, 3), set(), points((3, 3), "full")),
            generate((3, 3), {(1, 0)}, points((3, 3))+[(1, 1), (1, 2)]),
            generate((2,), set(), [(0,), (1,), (1,), (1,)]),
            generate((), set(), [()]*4),
            cube((4, 8, 8, 4, 4, 8))]):
        table, _ = anonymous(panel, Random(SEED+2000+j), loan)
        for f in (0, 1, 2):
            lower = independent(table)+(2*f+1)*len(table) if f == 2 else None
            result = trial(table, f, loan, totals, old=f < 2, price=lower,
                           include=(j == 3 and f == 2))
            rows.append(dict(case=j, **result))

    # Higher budgets. Compare independent lower bounds for several distinct
    # support and location types. The larger sets use sampled serials.
    for f in (3, 4):
        for j, panel in enumerate([
                cube((4, 8, 8, 4, 4, 8)),
                cube((12, 12, 4, 8, 4, 12)),
                generate((3, 3), {(0, 1)}, points((3, 3), "full")),
                generate((2,), set(), [(0,), (1,), (0,), (1,)]),
                generate((), set(), [()]*6)]):
            seed = SEED+3000+10*f+j
            table, _ = anonymous(panel, Random(seed), loan)
            lower = independent(table)+(2*f+1)*len(table)
            result = trial(table, f, loan, totals, price=lower,
                           seed=None if f == 3 and j in (0, 1, 3) else seed)
            rows.append(dict(case=j, **result))
    return dict(totals=dict(totals), rows=rows)


def thresholds(loan):
    totals, rows = Counter(), []
    for f, side in ((1, 5), (2, 9)):
        for diagonal in (True, False):
            holes = {(i, i) for i in range(side)}
            if not diagonal:
                holes.difference_update({(3, 3), (4, 4)})
                holes.update({(1, 2), (2, 1)})
            cells = [pt for pt in points((side, side), "full") if pt not in holes]
            panel = generate((side, side), {(0, 1), (1, 0)}, cells)
            expected = len(panel)*(2*f+1)+2+int(not diagonal)
            for j in (0, 1):
                seed = SEED+4000+f*10+j
                table, _ = anonymous(panel, Random(seed), loan)
                result = trial(table, f, loan, totals, price=expected,
                               seed=seed if f == 2 else None, old=f == 1)
                rows.append(dict(side=side, diagonal=diagonal, seed=seed, **result))
    return dict(totals=dict(totals), rows=rows)


def negatives(loan):
    table = generate((2,), set(), [(0,), (1,), (1,)])
    table[0][1] = 12
    refused = []
    for panel, f in ((table, 2), ([[3, 1], [4, 3]], 2), ([[3, 4], [4, 3]], -1)):
        try:
            solve(panel, f, loan)
        except ValueError as err:
            refused.append(str(err))
    check(refused == ["Changing peer letter", "External alphabet", "Negative fault allowance"],
          "Out-of-scope input")
    return refused


def evaluate():
    loan = Loan(SEED)
    pin = sources()
    result = dict(sources=pin, refused=negatives(loan), control=control(loan))
    for stage in (geometry, thresholds, corners):
        result[stage.__name__] = data = stage(loan)
        print(stage.__name__, data["totals"], flush=True)
    result["receipt"] = loan.receipt()
    check(pin == sources(), "Sources changed")
    return result


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)

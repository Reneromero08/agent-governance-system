"""Check the projected game, the physical deployment and the graph prediction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from random import Random
from runpy import run_path

from resolve import HERE, check, respond, solve
from direct import direct
from validate import control, inspect
from graphs import census, panel
from audit_plan import replay
from coordinate_cases import Loan, anonymous, bench, generate
from purchase import solve as previous

search = run_path(str(HERE.parent/"distributed_capacity"/"game.py"))["search"]
SEED = 12201139


def sources():
    files = ("PROTOCOL.md", "resolve.py", "direct.py", "graphs.py", "validate.py",
             "experiment.py", "../recovery_vote/proof.json", "../distributed_capacity/game.py",
             "../peer_projection/audit_plan.py", "../recovery_vote/purchase.py",
             "../recovery_vote/deploy.py", "../peer_projection/project.py",
             "../distributed_capacity/coordinate_cases.py", "../observer_capacity/shells.py")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in files}


def trial(table, f, loan, totals, price=None):
    plan, stats = solve(table, f, loan)
    totals.update(stats)
    totals["plans"] += 1
    totals["nodes"] += inspect(table, plan)
    cost = sum(plan.stock)
    check(price is None or price == cost, ("Price", cost, price, f))
    record = replay(table, plan, respond)
    totals["assignments"] += record["assignments"]
    return plan, dict(f=f, copies=cost, replay=record, states=stats["states"])


def four(loan):
    totals, early = Counter(), Counter()
    hist, examples, rows = [Counter() for _ in range(3)], {}, []
    for g in range(64):
        raw = panel(g)
        degree = sorted(sum(i in pair and (g >> j & 1) for j, pair in
                            enumerate(combinations(range(4), 2))) for i in range(4))
        path = degree == [1, 1, 2, 2]
        # Retrospective clean classification. A matching or its complement.
        balanced = degree in ([1]*4, [2]*4)
        group = dict(graph=g, degrees=degree, costs=[], checks=[])
        for f in range(3):
            price = 6*(2*f+1)+2+(path if f else not balanced)
            table = loan.carry(raw)
            plan, row = trial(table, f, loan, totals, price)
            hist[f][str(price)] += 1
            group["costs"].append(row["copies"])
            group["checks"].append(row["replay"]["digest"])
            if f == 1:
                cases, leaks, example = control(table, plan)
                early.update(cases=cases, leaks=leaks, panels=int(leaks > 0))
                group["leaks"] = leaks
                if g in (11, 41):
                    examples[str(g)] = dict(table=table, plan=asdict(plan), record=row,
                                            witness=example)
            # Relabel the targets and the exterior alphabet at each receiver.
            if f == 1 or g in (0, 11, 41, 63):
                fresh, _ = anonymous(raw, Random(SEED+100*f+g), loan)
                _, renamed = trial(fresh, f, loan, totals, price)
                totals["renamed"] += 1
                group["checks"].append(renamed["replay"]["digest"])
        rows.append(group)
    check(hist[1] == {"20": 52, "21": 12} and hist[2] == {"32": 52, "33": 12},
          "Registered counts")
    check(early["leaks"] and all(x["witness"] for x in examples.values()), "Control")
    return dict(totals=dict(totals), histograms=list(map(dict, hist)), rows=rows,
                early=dict(early), examples=examples)


def controls(loan):
    totals, rows = Counter(), []
    classical = [generate((2,), set(), [(0,), (1,), (1,)]),
                 generate((), set(), [()]*4),
                 generate((2, 2), {(0, 1), (1, 0)}, [(0, 1), (1, 0), (0, 0)])]
    for j, panel0 in enumerate(classical):
        table, _ = anonymous(panel0, Random(SEED+1000+j), loan)
        for f in range(3):
            old, _ = previous(table, f, loan)
            _, row = trial(table, f, loan, totals, sum(old.stock))
            rows.append(dict(case=j, comparison="previous", **row))
    for j, raw in enumerate([[[3, 12, 20], [4, 3, 8], [4, 12, 3]],
                             [[3, 4, 8, 12], [4, 3, 4, 4], [4, 4, 3, 4], [4, 4, 4, 3]],
                             [[3, 4, 8], [4, 3, 8], [4, 8, 3]]]):
        table = loan.carry(raw)
        for f in (0, 1):
            result = search(table, f)
            check(result["minimum"] == direct(table, f)["minimum"], "Direct disagreement")
            _, row = trial(table, f, loan, totals, result["minimum"])
            rows.append(dict(case=j, comparison="raw", raw_states=result["states"], **row))
    for j, (g, h) in enumerate([(41, 41), (0, 0), (11, 13), (18, 35), (23, 15)]):
        table, _ = anonymous(panel(g, h), Random(SEED+2000+j), loan)
        for f in range(3):
            _, row = trial(table, f, loan, totals)
            rows.append(dict(graphs=[g, h], comparison="replay", **row))
    # A higher-fault deployment with ambiguous noncomplementary signals.
    _, row = trial(loan.carry(panel(11, 13)), 3, loan, totals)
    rows.append(dict(graphs=[11, 13], comparison="replay", **row))
    return dict(totals=dict(totals), rows=rows)


def rejected(loan):
    refused = []
    for t, f in [([[2, 4], [4, 3]], 0), ([[3, 5], [4, 3]], 1),
                 ([[3, 0], [4, 3]], 0), ([[3]], -1)]:
        try:
            solve(t, f, loan)
        except ValueError as err:
            refused.append(str(err))
    check(refused == ["Private markers", "Exterior support", "Exterior support",
                      "Negative fault allowance"], "Input validation")
    return refused


def evaluate():
    pin, loan = sources(), Loan(SEED)
    result = dict(sources=pin, refused=rejected(loan))
    for stage in (four, controls):
        data = result[stage.__name__] = stage(loan)
        print(stage.__name__, data["totals"], data.get("early"), flush=True)
    result["census"] = census()
    print("census", sum(r["graphs"] for r in result["census"]["rows"]), flush=True)
    matched = []
    for g in (11, 41):
        for f in (0, 1):
            exact = direct(panel(g), f)
            check(exact["minimum"] == result["four"]["rows"][g]["costs"][f], "Direct price")
            matched.append(dict(graph=g, f=f, **exact))
            print("physical minimax", matched[-1], flush=True)
    result.update(matched=matched, receipt=loan.receipt())
    check(sources() == pin, "Inputs changed")
    return result


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)

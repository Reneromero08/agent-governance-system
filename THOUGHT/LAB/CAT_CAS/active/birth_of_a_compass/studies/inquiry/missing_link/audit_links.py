"""Audit every selected tree and independently optimize next controls and fixed lists with stopping.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from fractions import Fraction

import numpy as np

from link_source import (HOME, MAIN, UNIT, check, journal, read, representatives, rows,
                         seal, source_hashes)
from list_prices import index, original, tables

LOCK = {
    "budget.json": "f6014c5ecc8dbcc1d6a2901ecf3ffb63413eb4a543addfed26cda10f63061c27",
    "STOPPING.md": "4a0a9d7e25ff5f2d828d0a799fdfc3e7ddc29595fa16eb29c7e2e93c3bcf5c39",
}


def follow(tree, mass, z, total, cap):
    # Select after each actual response. For an early stop choose
    # any extension and sum away all its unread observations.
    lookup = index()[2]
    live = [(tree, (), ())]
    report = Counter()
    branches = []
    while live:
        node, actions, replies = live.pop()
        k = len(actions)
        if isinstance(node, list):
            check(len(node) == 3 and k < cap, "Branch budget")
            live.extend((node[b+1], actions+(node[0],), replies+(b,)) for b in (1, 0))
            continue
        position = (lookup.get(actions, 0),)+replies
        check(not actions or actions in lookup, "Missing extension")
        prob = np.asarray(mass[position], dtype=object).sum()
        signed = np.asarray(z[position], dtype=object).sum()
        check(prob > 0 and node == int(signed > 0), "Incorrect terminal action")
        report["gross"] += max(0, signed)
        report["spent"] += k*prob
        report["stop"+str(k)] += prob
        report["buy"] += node*prob
        branches.append(dict(controls=actions, replies=replies, weight=prob, signed=signed, buy=node))
    check(sum(report["stop"+str(k)] for k in range(4)) == total, "Tree probability")
    return report, branches


def optimize(data, fee, cap):
    two, one, stop2, best3, cost2, cost1, weight = data
    value2 = stop2 if cap == 2 else np.maximum(stop2, best3-fee*cost2)
    value1 = np.maximum.reduceat(value2.sum(axis=2), one, axis=0)-fee*cost1
    values = np.maximum(value1, 0).sum(axis=1)-fee*weight
    programs = index()[0]
    names = [programs[i][0] for i in two[one]]
    result = dict(A=0, B=0, link=0, best=max(0, values.max()))
    for x, v in zip(names, values):
        tag = "B" if x < 11 else "A" if x < 22 else "link"
        result[tag] = max(result[tag], v)
    return result, list(zip(names, values.tolist()))


def verify_case(entry, n, g, totals):
    programs, _, _, two, one = index()
    p, z, weight = tables(n, g)
    check(entry["weight"] == weight, "History")
    fixed3 = np.maximum(z, 0).sum(axis=3)
    stop = np.maximum(z.sum(axis=3), 0)
    mass = p.sum(axis=3)
    stop2 = stop[two]
    best3 = np.maximum.reduceat(fixed3, two, axis=0)
    cost2 = mass[two]
    cost1 = mass[two[one]].sum(axis=2)
    data = (two, one, stop2, best3, cost2, cost1, weight)
    pay2 = stop2.sum(axis=(1, 2))
    best2 = pay2.max()
    best_list = fixed3.sum(axis=(1, 2)).max()
    check(best2 == entry["gross_by_sequence"][0] and
          best_list == max(entry["gross_by_sequence"][1:]), "Fixed length")
    main = {}
    for plan in entry["policies"]:
        fee, cap = plan["fee"], plan["cap"]
        actual, branches = follow(plan["tree"], p, z, weight, cap)
        calculated, starts = optimize(data, fee, cap)
        check(calculated == plan["by_first"] and actual["gross"]-fee*actual["spent"] ==
              plan["net"] == calculated["best"], "Tree optimization")
        fixed = max(0, best2-2*fee*weight, best_list-3*fee*weight if cap == 3 else 0)
        check(plan["fixed"] == fixed, "Precommitted plan")
        totals[fee, cap].update({k: v*entry["multiplicity"] for k, v in actual.items()})
        if (fee, cap) == (MAIN, 3):
            # Give every preselected list an optimal stopping decision
            # after the first and second replies, but no rerouting.
            value = np.maximum(stop, fixed3-fee*mass)
            first = np.maximum(value.sum(axis=2)-fee*mass.sum(axis=2), 0)
            options = first.sum(axis=1)-fee*weight
            k = int(options.argmax())
            timed = max(0, options[k])
            best_by_prefix = np.maximum.reduceat(pay2, one)
            restricted = max([0]+[v for (x, v), q in zip(starts, best_by_prefix)
                                  if x < 22 or q == best2])
            check(fixed <= timed <= plan["net"] and restricted <= plan["net"], "Stop control")
            main = dict(h=entry["h"], weight=weight, feedback=plan["net"], fixed=fixed,
                        stopping=timed, restricted=restricted, best_list=programs[k] if timed else [],
                        best_first=[x for x, v in starts if v == plan["net"] and v > 0],
                        best_two_links=[x for (x, _), q in zip(starts, best_by_prefix)
                                        if x >= 22 and q == best2],
                        all_first=starts, selected=plan["tree"], leaves=branches)
    return main


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Inputs")
    reports = read("budget.json")
    costs = {(r["fee"], r["cap"]): Counter() for r in reports["cases"]}
    counts = representatives()[0]
    check({e["h"]: e["multiplicity"] for e in rows("trees.jsonl")} == counts, "Warm classes")
    mass, ticket = original()
    raw, totals = bytearray(), Counter()
    for i, record in enumerate(rows("trees.jsonl")):
        h, count = record["h"], record["multiplicity"]
        main = verify_case(record, mass[h], ticket[h], costs)
        raw.extend(journal(main))
        for k in ("feedback", "fixed", "stopping", "restricted"):
            totals[k] += main[k]*count
        for k in ("stopping", "restricted"):
            totals["strict_"+k] += (main["feedback"] > main[k])*count*main["weight"]
        if (i+1) % 32 == 0:
            print("Independently priced", i+1, "classes", flush=True)
    for row in reports["cases"]:
        a = costs[row["fee"], row["cap"]]
        for key in ("stop0", "stop1", "stop2", "stop3", "gross", "spent"):
            check(a[key] == row["sums"].get(key, 0), "Aggregate replay")
    weight = reports["path_weight"]
    seal("stopping.jsonl", bytes(raw), write)
    files = [*LOCK, "list_prices.py", "audit_links.py", "stopping.jsonl"]
    out = dict(hashes=source_hashes(HOME, files), totals=dict(totals), path_weight=weight,
               unit=UNIT, gain={k: v/(weight if k.startswith("strict") else weight*UNIT)
                                for k, v in totals.items()}, programs=len(index()[0]),
               trees=sum(len(row["policies"]) for row in rows("trees.jsonl")),
               buy={str(key): str(Fraction(c["buy"], weight)) for key, c in costs.items()})
    seal("stopping.json", out, write)
    print("Stopping", out["gain"], flush=True)
    return out

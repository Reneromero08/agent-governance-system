"""Evaluate sealed forecasts under each actual traversal and account for every reading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256

from landing_source import (FEE_SCALE, HOME, PANEL, POLICIES, SCALE, TIMES, check, journal,
                            read, rows, seal, source_hashes)
from motion import KEYS
from apparatus import ring, wiring
from use_landing import DENOM, choose, oracle, realized

LOCK = {
    "forecast.jsonl": "c266904d0626cbe907dbc626207b85fa3d1b7f3858a46a7106ebeec3a6efb817",
    "frozen.json": "f0ea78002af5d05fa2ba5e9dd3edf68df532e9c2d9c3ffdf135427f97ae16afc",
    "population.json": "a952b8220cff050cb067586a52c1e78feedfdd7e280a2ba23e5909cba590e644",
}


def physical(panel, slot):
    cycle = ring(wiring(panel)[slot])
    edges = [tuple(sorted((x, cycle[i-1]))) for i, x in enumerate(cycle)]
    return KEYS.index(tuple(sorted(edges)))


def score(report, ceiling, groups):
    panel, slot, rule = report["panel"], report["slot"], report["policy"]
    outcomes = []
    for record in report["records"]:
        t, forecast = record["size"], record["prediction"]
        plan = choose(forecast)
        target = physical(panel, slot)
        net, observed = realized(plan, target)
        check(net <= ceiling, "Value above full information")
        top = max(forecast)
        right = Fraction(int(forecast[target] == top), forecast.count(top))
        squared = sum((v-int(i == target)*sum(forecast))**2
                      for i, v in enumerate(forecast))/sum(forecast)**2
        tally = groups[rule, t, panel]
        tally.update(dict(paths=1, correct=right, value=net, probes=observed,
                          brier=squared, negative=int(net < 0), none=int(observed == 0),
                          paid=sum(record["counts"]), two=record["counts"][2],
                          zero=record["counts"][0]))
        outcomes.append(dict(size=t, value=net, probes=observed, correct=str(right),
                             policy=sha256(plan.tobytes()).hexdigest()))
    return dict(panel=panel, slot=slot, rule=rule, graph=target, rows=outcomes)


def report(rule, size, groups):
    parts = [groups[rule, size, k] for k in range(PANEL)]
    # Counter addition would drop negative values.
    z = Counter()
    for g in parts:
        check(g["paths"] == 44 and g["paid"] == 44*size, "Unbalanced panel")
        z.update(g)
    n = z["paths"]
    v = Fraction(z["value"], DENOM*n)
    priced = v-Fraction(11, FEE_SCALE)
    cost = Fraction(2*size, FEE_SCALE)
    forecast = dict(top=float(z["correct"]/n), brier=z["brier"]/n, negative=z["negative"],
                    abstain=z["none"], lag2=z["two"]/n, lag0=z["zero"]/n)
    return dict(policy=rule, size=size, sums={**z, "correct": str(z["correct"])},
                accuracy=forecast, incremental=float(v), all_reads=float(priced),
                deployment_probes=z["probes"]/(SCALE*n),
                complete={str(h): float(priced-cost/h) for h in (100, 1000)},
                strictly_profitable=int(cost//priced)+1 if priced > 0 else None,
                panels=[dict(incremental=p["value"]/(44*DENOM), top=float(p["correct"]/44),
                             numerator=p["value"]) for p in parts])


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Prediction integrity")
    tab = oracle()
    ceiling = tab["both"]*DENOM
    groups = {(rule, t, panel): Counter() for rule in POLICIES for t in TIMES for panel in range(PANEL)}
    raw, seen = bytearray(), set()
    for entry in rows("forecast.jsonl"):
        key = entry["panel"], entry["slot"], entry["policy"]
        check(key not in seen and 0 <= key[1] < 44, "Training path")
        seen.add(key)
        raw.extend(journal(score(entry, ceiling, groups)))
    seal("values.jsonl", bytes(raw), write)
    reports = [report(name, t, groups) for t in TIMES for name in POLICIES]
    for r in reports:
        if r["size"] == 512:
            print("Primary", r["policy"], r["accuracy"], r["incremental"], flush=True)
    deps = [*LOCK, "use_landing.py", "score_landing.py", "values.jsonl"]
    out = dict(hashes=source_hashes(HOME, deps), oracle={k: str(v) for k, v in tab.items()},
               denominator=DENOM, mass=SCALE, reports=reports)
    seal("scores.json", out, write)
    return out

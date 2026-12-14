"""Charge every arm independently, keep duplicated order probes and recodings out of uncertainty estimates.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from random import Random
from statistics import mean

from rank_orders import check
from banks import PRIMARY
from last_layer import ARMS


def credit(r,name):
    return int(r["arms"][name]["mask"] is not None)


def block(data):
    result = dict(n=len(data),eligible=sum(bool(r["state"]) for r,t in data),
                  optimal=sum(t["cost"] for r,t in data),starting=sum(t["initial"] for r,t in data))
    for a in ARMS:
        rows = [r["arms"][a] for r,t in data]
        diffs = [credit(r,"learned")-credit(r,a) for r,t in data]
        result[a] = dict(solved=sum(credit(r,a) for r,t in data),calls=sum(z["visits"] for z in rows),
                   peak=max(z["peak"] for z in rows),paid=sum(
                   t["cost"] if credit(r,a) else t["initial"] for r,t in data),
                   wins=diffs.count(1),losses=diffs.count(-1),delta=mean(diffs))
    return result


def interval(data,a):
    diffs = [credit(r,"learned")-credit(r,a) for r,t in data]
    rng = Random(10844113)
    n = len(data)
    boot = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(10000))
    return [boot[249],boot[9749]]


def report(pools):
    all_cases = pools[0]+pools[1]
    main = [[(r,t) for r,t in pool if t["group"] in PRIMARY] for pool in pools]
    primary = main[0]+main[1]
    check([len(c) for c in main]==[96,96] and len({r["source"] for r,t in all_cases})==288,
          "Duplicates or lost cases")
    both = block(primary)
    cohorts = [block(c) for c in main]
    by = {name:block([(r,t) for r,t in all_cases if t["group"]==name])
          for name in sorted({t["group"] for r,t in all_cases})}
    cis = {arm:interval(primary,arm) for arm in ("parent","constant","shuffle","reverse")}
    losses = sum(credit(r,"parent")>credit(r,"learned") and t["guaranteed"] for r,t in all_cases)
    useful = (both["parent"]["delta"]>=.05 and not losses
              and all(b["parent"]["delta"]>0 for b in cohorts))
    strong = useful and cis["parent"][0]>0 and cis["shuffle"][0]>0
    regimes = {}
    for r,t in primary:
        if r["orders"]:
            regimes.setdefault(str(r["orders"]["learned"]),[]).append((r,t))
    return dict(primary=both,cohorts=cohorts,by_type=by,intervals=cis,all=block(all_cases),
                branch={name:block(c) for name,c in regimes.items()},guaranteed_losses=losses,
                useful=useful,beats_both=strong)

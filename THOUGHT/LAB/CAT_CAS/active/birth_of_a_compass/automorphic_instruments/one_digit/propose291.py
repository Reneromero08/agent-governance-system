"""Synthesize one comparison from unlabelled calibration orbits per context.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh propose291.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn relative invariants before seeing any collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: fixed catalogue with synthetic calibration and spatial intervals
"""
from collections import defaultdict
from decimal import Decimal
from itertools import permutations, product
from pathlib import Path
import json

import numpy as np

from design282 import check, pin, save

GAS = "sealed286.json"
PLAN = Path(__file__).resolve().parents[5]/"_research/gates/primon-invariant/003.plan.json"
SLOTS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def learn():
    # No wave IDs, outcomes, comparison template or sign labels.
    u = (-1,0,1)
    x = np.array(list(product(u,repeat=6)),dtype=np.int16)
    w = np.array(list(product(u,repeat=7)),dtype=np.int16)
    def evaluate(z,den=1):
        return z@w[:,:6].T + den*w[:,6] > 0
    start = evaluate(x)
    keep = start.any(axis=0) & ~start.all(axis=0)
    counts = [len(w),int(keep.sum())]
    for z,d in [(x+7,1),(x,2),(np.where(x<0,-7,x),1),(np.where(x>0,7,x),1)]:
        keep &= (start==evaluate(z,d)).all(axis=0)
        counts.append(int(keep.sum()))
    return counts,w[keep].tolist()


def catalog():
    check(pin(GAS)=="da13f21aa54bed9f5ca33f8d6b712a74c78f39f48b17593897f5584972b80deb","gas")
    rows = json.loads(Path(GAS).read_bytes(),parse_float=Decimal)["rows"]
    check([r["id"] for r in rows]==list(range(76)),"IDs")
    return [tuple(round(v*10**12) for v in r["gas"]["mu"]) for r in rows]


def forecast(mu,a,b):
    d = [x-y for x,y in zip(mu[a],mu[b],strict=True)]
    # Common positive weight is immaterial.
    x = tuple(d[i]*d[j] for i,j in SLOTS)
    return (a,*((v>0)-(v<0) for v in x[3:])),x


def tasks():
    for s,t,n in [(38,57,9),(47,66,10)]:
        yield [(a,b) for i,j in [(s,t),(t,s)] for a in range(i,i+n) for b in range(j,j+n)]
    for ids in [list(range(19))+list(range(38,56)),list(range(19,38))+list(range(56,76))]:
        yield list(permutations([i for i in ids if i not in (47,67,71,73)],2))


def choose(xs,ops):
    def key(op):
        i,j = op
        margins = [x[i]-x[j] for x in xs]
        positive = sum(v>0 for v in margins)
        return -min(positive,len(xs)-positive),-min(map(abs,margins)),-positive,i,j
    return min(ops,key=key),min(ops,key=lambda op:(key(op)[0],op))


def run():
    counts,forms = learn()
    # Test the predicted class AFTER calibration. Do not supply a missing rule.
    check(len(forms)==30 and all(sorted(w[:6])==[-1,0,0,0,0,1] and w[6]==0
                                 for w in forms),"class prediction")
    ops = sorted((w.index(1),w.index(-1)) for w in forms)
    mu = catalog()
    out = dict(gas=pin(GAS),plan=pin(PLAN),counts=counts,forms=forms,panels=[])
    for pairs in tasks():
        buckets = defaultdict(list)
        for a,b in pairs:
            k,x = forecast(mu,a,b)
            buckets[k].append(x)
        schedules = []
        for k,xs in sorted(buckets.items()):
            best,plain = choose(xs,ops)
            schedules.append(dict(k=k,op=best,plain=plain,
                                  reversed_change=choose(xs[::-1],ops)!=(best,plain)))
        out["panels"].append(dict(pairs=pairs,schedules=schedules))
    save("sealed291.json",out)
    print(counts,[(len(p["pairs"]),len(p["schedules"])) for p in out["panels"]])


if __name__=="__main__":
    run()

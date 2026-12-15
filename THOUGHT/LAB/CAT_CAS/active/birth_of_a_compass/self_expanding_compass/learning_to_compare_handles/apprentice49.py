"""Induce a signed relational test in isolation. No simulator import.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generating_refutations"))
from rivals47 import check,select,packet,read,project,cost


def force(xs,memory,ranking,meter):
    best,charge,_ = select(xs,memory,ranking)
    meter["choice"] += charge
    if best is None:
        return {}
    start = len(xs)-224 if best["start"] else 0
    bits = packet(xs[start:])
    meter["pack"] += 2*bits[0]
    family = []
    for d in range(1,57):
        for p in (-1,1):
            meter["candidates"] += 1
            fit = read(bits,d,p,6,0,meter)
            if fit is None:
                continue
            _,u,v,_ = fit
            family.append(dict(p=p,cycle=[((u>>j)&1)-((v>>j)&1) for j in range(d)]))
            meter["decode"] += d
    agreed = {}
    for t in range(start,len(xs)):
        meter["visits"] += 1
        if not xs[t] and family:
            signs = {project(r,t-len(xs)) for r in family}
            meter["project"] += len(family)
            if len(signs)==1 and 0 not in signs:
                agreed[t] = signs.pop()
    return agreed


def search(pairs,meter,skip=-1):
    votes = defaultdict(Counter)
    seen = defaultdict(set)
    for b,y,probes in pairs:
        meter["scans"] += 1
        if b==skip:
            continue
        for i,j,v in probes:
            votes[i,j][v*y] += 1
            seen[i,j].add((b,y))
            meter["accumulate"] += 4
    stats = []
    candidates = []
    for (i,j),dist in sorted(votes.items()):
        counts = [sum(s==y for b,s in seen[i,j]) for y in (-1,1)]
        meter["rank"] += 5+2*len(seen[i,j])
        stats.append([i,j,dist[-1],dist[1],*counts])
        if min(counts)>=2 and len(dist)==1:
            candidates.append((-sum(dist.values()),i,j,next(iter(dist))))
    if not candidates:
        return [],stats
    _,i,j,v = min(candidates)
    return [i,j,int(v>0)],stats


def learn(streams,memory,ranking):
    check(len(streams)==51 and all(len(r)==639 for r in streams))
    work = Counter()
    pairs = []
    for k,stream in enumerate(streams):
        check(all(x in (-1,0,1) and (not x or not obs) for x,obs in stream))
        labels = force([r[0] for r in stream],memory,ranking,work)
        pairs.extend((k//3,y,stream[t][1]) for t,y in labels.items())
    work["pack_cost"] = cost(work)
    answer,stats = search(pairs,work)
    history = [search(pairs,work,b)[0] for b in range(17)]
    targets = [r[1] for r in pairs]
    Random(495507).shuffle(targets)
    work["shuffle"] += len(targets)
    noise,_ = search([(b,y,p) for (b,_,p),y in zip(pairs,targets,strict=True)],work)
    stable = all(x==answer for x in history)
    return dict(message=answer if stable and not noise else [],forced=len(pairs),votes=stats,
                proposed=answer,without=history,shuffled=noise,work=work)


if __name__=="__main__":
    print(json.dumps(learn(*json.load(sys.stdin))))

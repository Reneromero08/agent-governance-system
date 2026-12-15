"""Give an erased reading a sign only through agreement of the other readings.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import json
from random import Random

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"generating_refutations"))
from rivals47 import project,select,packet,read,cost,check


def labels(trails,memory,ranking):
    """A blank is never used as evidence for its own direction."""
    meter = Counter()
    labels = []
    for i,rows in enumerate(trails):
        xs = [x for a,s,f,x in rows]
        check(len(xs)==639 and all(a in (16,17) and x in (0,2*a-33) for a,s,f,x in rows))
        chosen,work,_ = select(xs,memory,ranking)
        meter["select"] += work
        if chosen is None:
            continue
        # Use the active rule in the inherited representation on the longer logs.
        start = len(xs)-224 if chosen["start"] else 0
        bits = packet(xs[start:])
        meter["pack"] += 2*bits[0]
        laws = []
        for d in range(1,57):
            for p in (-1,1):
                meter["candidates"] += 1
                rec = read(bits,d,p,6,0,meter)
                if rec is not None:
                    _,u,v,_ = rec
                    cycle = [((u>>j)&1)-((v>>j)&1) for j in range(d)]
                    laws.append(dict(p=p,cycle=cycle))
                    meter["decode"] += d
        if not laws:
            continue
        meter["active"] += 1
        for t in range(start,len(rows)):
            a,s,f,x = rows[t]
            meter["visits"] += 1
            if x:
                continue
            signs = {project(r,t-len(xs)) for r in laws}
            meter["check"] += len(laws)
            if len(signs)==1 and 0 not in signs:
                labels.append((i//3,a,s,f,signs.pop()))
    meter["packed_work"] = cost(meter)
    return labels,meter


def fit(records):
    votes = defaultdict(Counter)
    locations = defaultdict(set)
    for bag,a,site,fee,y in records:
        key = site,fee
        votes[key][y*(2*a-33)] += 1
        locations[key].add((bag%2,a))
    chosen = []
    stats = []
    for key,c in sorted(votes.items()):
        stats.append([*key,c[-1],c[1],len(locations[key])])
        if len(c)==1 and len(locations[key])==4:
            chosen.append([*key,next(iter(c))])
    return chosen,stats


def study(trails,memory,ranking):
    check(len(trails)==51)
    labeled,meter = labels(trails,memory,ranking)
    atoms,table = fit(labeled)
    rng = Random(48033)
    targets = [r[-1] for r in labeled]
    rng.shuffle(targets)
    null,_ = fit([(*r[:-1],y) for r,y in zip(labeled,targets,strict=True)])
    stability = []
    for b in range(17):
        selected,_ = fit([r for r in labeled if r[0]!=b])
        stability.append(selected)
    check(len(atoms)<=1 and all(row==atoms for row in stability))
    # Supply the simulator with empirical opportunities on the paid stream.
    # Retained signs are taken as faithful by this model. Missing labels
    # without a unanimous completion do not enter these rate estimates.
    m = sum(bool(x) for rows in trails for a,s,f,x in rows)
    rates = [[0,0],[m,m]]
    for bag,a,s,f,y in labeled:
        idx = int(2*a-33==y)
        rates[idx][1] += 1
        rates[idx][0] += int([s,f,y*(2*a-33)] in atoms)
    return dict(table=table,atoms=atoms,heldout=stability,shuffled=null,
                charges=meter,assignments=len(labeled),fit_passes=19,rates=rates)


if __name__=="__main__":
    print(json.dumps(study(*json.load(sys.stdin))))

"""Reuse the packed reader and let old conflicts change the ranking of laws.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"generating_memory"))
from memory45 import read, packet, project, cost, check
from fork45 import reconstruct, witness


def candidates(xs,program,gate):
    depth,signed,cut,rank = program
    check(signed==cut==1 and rank==0)
    bits = packet(xs)
    counts = Counter()
    options = []
    for d in range(1,57):
        for p in (1,-1):
            counts["candidates"] += 1
            row = read(bits,d,p,depth,cut,counts)
            if row is None:
                continue
            start,a,b,hits = row
            if hits<gate:
                continue
            cycle = [((a>>j)&1)-((b>>j)&1) for j in range(d)]
            rule = dict(start=start,hits=hits,cycle=cycle,p=p)
            counts["decode"] += d
            check(reconstruct(xs,start,d,p)==(cycle,hits))
            options.append(rule)
    return options,cost(counts)+len(xs)


def audit(xs,rule):
    """Earlier rows are part of the original bill. Price every extra inspection."""
    clashes = retired = 0
    for i in range(rule["start"]):
        if not xs[i]:
            continue
        retired += 1
        clashes += xs[i]*project(rule,i-len(xs))<0
    return dict(contradictions=clashes,retired=retired,age=rule["start"],
                holes=rule["cycle"].count(0),hits=rule["hits"])


def choose(features,rule):
    key,weight = rule
    choices = []
    for i,r in enumerate(features):
        if key=="hard" and r["retired"]:
            continue
        penalty = r.get(key,0)*weight
        choices.append((r["hits"]-penalty,r["hits"],-i))
    return -max(choices)[2] if choices else None


def select(xs,memory,rule):
    pool,work = candidates(xs,*memory)
    if not pool:
        return None,work,{}
    features = [audit(xs,r) for r in pool]
    work += sum(4*r["start"]+len(r["cycle"])+4 for r in pool)
    old = choose(features,("none",0))
    new = choose(features,rule)
    info = dict(rivals=len(pool),changed=int(old!=new),rejected=int(new is None),
                prior=features[old],winner=None if new is None else features[new])
    if new is None:
        return None,work,info
    r = pool[new]
    r["fork"] = witness(r["cycle"],r["p"])
    if r["fork"]:
        work += 3*len(r["cycle"])
    return r,work,info

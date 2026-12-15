"""After scoring, ask whether a single allowed discrepancy can forge a clean transcript.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from collections import Counter
from itertools import combinations,islice
import sys
import numpy as np
from source64 import require,hashes,seal,fetch,digest
from cases64 import cases,grouping
from planner64 import build
from run64 import files,READER


def restricted(n):
    if n==1:
        yield (0,)
    else:
        for p in restricted(n-1):
            for j in range(max(p)+2):
                yield p+(j,)


def physical(tree,deck,w,h,where=-1,add=0):
    # Quarter-turn errors are applied to a single non-reference reading.
    top = tree
    k = 0
    sign = 0
    path = []
    while len(top)==3:
        j,a,branch = top
        value = sum(v*(w>>i&1) for i,v in zip(deck[j],a))
        if k==0:
            anchor = 4*value+h
            top = branch["*"]
        else:
            ticks = (4*value+4*add*(where==k)-anchor)%16
            folded = min(ticks,16-ticks)
            r = (1,3,7,5).index(folded)
            path.append((j,tuple(a),r))
            if not sign and r in (1,3):
                sign = 1 if r==1 else -1
            key = str((-r if sign<0 else r)%4)
            if key not in branch:
                return None,path
            top = branch[key]
        k += 1
    return (top[0],sign*top[1]),path


def falsify(tree,W,deck):
    tasks = [(w,h) for w in W for h in (-1,1)]
    people = np.array([w for w,h in tasks])
    polarity = np.array([h for w,h in tasks])
    def value(j,a):
        return sum(g*((people>>i)&1) for i,g in zip(deck[j],a))
    ref = value(tree[0],tree[1])
    counts = Counter()
    witness = None
    # Two ways to count collisions. Run every physical fault forward.
    # Then use the clean question paths as fixed menus for the putative
    # source worlds and count Hamming distance one to every clean trace.
    into = Counter()
    expected = Counter()
    for t,(w,h) in enumerate(tasks):
        ans,path = physical(tree,deck,w,h)
        require(ans==(w,h),"nominal")
        counts.update(nominal=1,cells=len(path)*len(tasks))
        distance = np.zeros(len(tasks),dtype=np.int16)
        for j,a,r in path:
            distance += ((value(j,a)-ref)*polarity)%4!=r
        require(list(np.flatnonzero(distance==0))==[t],"multiple nominal sources")
        for v in np.flatnonzero(distance==1):
            expected[(tasks[v],ans)] += 1
        counts["certifiable"] += int(not np.any(distance==1))
        counts["world_certifiable"] += int(not np.any((distance==1)&(people!=w)))
        for index in range(1,len(path)+1):
            for shift in (1,2,3):
                out,trace = physical(tree,deck,w,h,index,shift)
                counts.update(perturbed=1,extra_observations=len(trace)+1)
                if out is None:
                    counts["refusal"] += 1
                    continue
                require(out!=ans,"undetected benign branch")
                into[(ans,out)] += 1
                counts["false_joint"] += 1
                counts["wrong_world"] += int(out[0]!=w)
                counts["wrong_setting"] += int(out[1]!=h)
                if witness is None and out[0]!=w:
                    witness = [ans,out,index,shift,trace]
    require(into==expected,"forward and inverse disagreement")
    return dict(counts),witness


def audit(mode):
    report,sha = fetch("results64")
    require(report["sources"]==files() and report["reader"]==READER,"version")
    # Already cold-decoded in run64. Independently select the stored
    # proposal and coefficients directly from the frozen calibration.
    packet,key = fetch("reader64")
    school,s = fetch("school64")
    require(key==READER and packet["receipt"]==s,"parent")
    lesson = school["lesson"]
    program = dict(base=lesson["ancestor"][0],edit=lesson["proposal"]["edit"],
                   seeds=lesson["capacity"]["history"][:2],flip=lesson["flip"],
                   rule=lesson["capacity"]["coeff"])
    universe = sorted(sum(1<<i for i,(a,b) in enumerate(combinations(labels,2)) if a==b)
                      for labels in restricted(6))
    require(universe==grouping(),"canonical equality")
    totals = {k:Counter() for k in ("learn","early")}
    examples = []
    for j,case in islice(enumerate(cases()),1,13):
        name,W,deck,limit,_ = case
        row = report["rows"][j]
        require(name=="B4" and row["public"]==digest(case),"menu")
        for arm in totals:
            tree,cost = build(W,deck,limit,program,arm,True)
            require([digest(tree),cost]==row["arms"][arm][:2],"tree")
            if tree is None:
                continue
            charges,sample = falsify(tree,W,deck)
            examples.append([j,arm,charges,sample])
            totals[arm].update(charges)
    print(totals,flush=True)
    seal("stress64",dict(parent=sha,sources=hashes("stress64.py"),totals=totals,
                         cases=examples,partitions=len(universe)),mode)


if __name__=="__main__":
    audit(sys.argv[1])

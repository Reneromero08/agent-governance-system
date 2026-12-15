"""A falsification attempt outside the two original obstructions.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, new wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B blind62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter
from itertools import combinations
from math import comb
from random import Random
import sys
from relative62 import (word,encode,atlas,candidates,simulate,anchored,phase,
                         load,READER,provenance,interventions,topology,wiring)
from source62 import require,fetch,seal,hashes

N,M,K = 17,9,5
PANEL = range(64)
ARMS = ("four","five","learn","greedy","fixed","address","sample","wide","wide_same")


def sources():
    return dict(parent=provenance(),files=hashes("blind62.py","relative62.py","FRAMES.md"))


def opening(gen,i):
    seed = 62634100+i
    wire = wiring(gen,N,M,12,seed)
    x = encode(Random(seed+71291).sample(range(N),K))
    y = word(x,wire[:M])
    W = [w for js in interventions(N,K) if word(w:=encode(js),wire[:M])==y]
    return wire,y,W


def design(W,wire,code,old):
    Y = {w:w for w in W}
    blocked = set(wire)
    legal = tuple(encode(a) for a in combinations(range(N),3) if encode(a) not in blocked)
    plans = {}
    for arm in ARMS:
        c = Counter()
        kind = "binary" if arm in ("four","five") else "relative"
        limit = 5 if arm=="five" else 4
        root = None
        if len(W)==1:
            tree = [W[0]]
        elif kind=="binary":
            tree = anchored(W,Y,legal,kind,None,limit,c)
        elif len(W)>36:
            c["unreachable"] += 1
            tree = None
        else:
            program = {"fixed":221,"address":1}.get(arm,code)
            if arm in ("wide","sample"):
                root = legal[0]
            else:
                root = next(candidates(W,Y,N,K,program,old,blocked,0,c),None)
            pool = "sample" if arm=="sample" else arm not in ("wide","wide_same")
            tree = None if root is None else atlas(W,Y,N,K,program,old,blocked,legal,root,pool,c,
                                                    arm!="greedy",3)
        plans[arm] = [kind,limit,root,c,tree]
    return plans


def acquire(mode):
    code,old,reader = load()
    require(reader==READER,"reader")
    gen = topology()
    cases = []
    for i in PANEL:
        wire,y,W = opening(gen,i)
        cases.append([y,len(W),design(W,wire,code,old)])
        if i%16==15:
            print("planned",i+1,flush=True)
    seal("plans62",dict(reader=reader,sources=sources(),cases=cases),mode)


def grade(mode):
    plans,key = fetch("plans62")
    require(plans["sources"]==sources() and plans["reader"]==READER,"drift")
    gen = topology()
    totals = {}
    work = {arm:Counter() for arm in ARMS}
    receipts = []
    for i,(y,h,trees) in zip(PANEL,plans["cases"],strict=True):
        wire,bits,W = opening(gen,i)
        require(bits==y and len(W)==h and set(trees)==set(ARMS),"cases")
        # Independently compute compatible worlds using site membership.
        rows = [{j for j in range(N) if q>>j&1} for q in wire[:M]]
        expected = [encode(s) for s in interventions(N,K) if
                    all(len(q.intersection(s))%2==(y>>j&1) for j,q in enumerate(rows))]
        require(expected==W,"missing world")
        legal = {encode(a) for a in combinations(range(N),3)}-set(wire)
        Y = {w:w for w in W}
        group = "small" if h<=16 else "middle" if h<=36 else "large"
        detail = {}
        for arm,(kind,limit,first,c,tree) in trees.items():
            require(limit==(5 if arm=="five" else 4) and kind==(
                        "binary" if arm in ("four","five") else "relative"),"interface")
            if tree is not None and first is not None:
                require(tree[0]==first,"root")
            bill = simulate(tree,W,Y,legal,kind,limit) if tree is not None else {}
            solved = int(bill.get("won")==h)
            require(not solved or h<=(1<<limit if kind=="binary" else 36),"capacity")
            detail[arm] = dict(solved=solved,bill=bill)
            work[arm].update(c)
            for suite in (group,"all"):
                total = totals.setdefault(suite,{}).setdefault(arm,Counter())
                total.update(games=1,possible_worlds=h,forced=solved,no_tree=int(tree is None),
                             opened=M,enumerated=sum(comb(N,j) for j in range(K+1)))
                total.update(bill)
        receipts.append([h,detail])
    for group in totals:
        print(group,[(a,v["forced"],v["games"]) for a,v in totals[group].items()],flush=True)
    pairs = {}
    for a in ARMS:
        matches = Counter()
        for h,scores in receipts:
            v,b = scores["learn"],scores[a]
            matches.update(won=int(v["solved"]>b["solved"]),lost=int(v["solved"]<b["solved"]))
            if v["solved"] and b["solved"]:
                matches.update(both=1,data=v["bill"]["data"],other=b["bill"]["data"],worlds=h)
        pairs[a] = matches
    mid = totals.get("middle",{})
    gates = dict(escape=mid.get("learn",{}).get("forced",0)>0,
                 general=totals["all"]["learn"]["forced"]==sum(h<=36 for h,_ in receipts),
                 advantage=all(pairs[a]["won"]>pairs[a]["lost"] and
                               pairs[a]["data"]<=pairs[a]["other"] for a in ARMS if a!="learn"))
    print(gates,flush=True)
    seal("blind62",dict(source=key,receipts=receipts,totals=totals,pairs=pairs,work=work,gates=gates),mode)


if __name__=="__main__":
    require(sys.argv[1:] in (["check"],["record"]),"mode")
    acquire(sys.argv[1])
    grade(sys.argv[1])

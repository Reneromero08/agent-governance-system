"""Can the correction forecast its next success before a larger trial?

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, untouched 19-site wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B transfer62.py check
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
from source62 import require,fetch,seal,hashes
from relative62 import (word,encode,interventions,wiring,topology,load,READER,
                        candidates,simulate,anchored)
from blind62 import sources
from capacity62 import solve

N,M,K = 19,10,5
ARMS = ("learn","first","fixed","address","random","lex","four","five")
PANEL = range(64)


def input_files():
    return dict(parent=sources(),search=hashes("capacity62.py","transfer62.py","TRANSFER.md"))


def task(gen,i):
    seed = 62726100+i
    wire = wiring(gen,N,M,12,seed)
    opening = word(encode(Random(seed+71291).sample(range(N),K)),wire[:M])
    W = [w for js in interventions(N,K) if word(w:=encode(js),wire[:M])==opening]
    return wire,opening,W


def propose(W,blocked,i,code,old):
    Y = {w:w for w in W}
    legal = [encode(s) for s in combinations(range(N),3) if encode(s) not in blocked]
    result = {}
    bank = {}
    for arm in ARMS:
        c = Counter()
        if arm in ("four","five"):
            d = 5 if arm=="five" else 4
            tree = anchored(W,Y,legal,"binary",None,d,c)
            result[arm] = [[],c,tree]
            continue
        tree = None
        used = []
        if len(W)<=36:
            if arm=="random":
                generator = Random(62737221+i).sample(legal,8)
            elif arm=="lex":
                generator = legal[:8]
            else:
                program = {"fixed":221,"address":1}.get(arm,code)
                generator = candidates(W,Y,N,K,program,old,blocked,0,c)
            for q in generator:
                require(q in legal and q not in used,"bad root")
                used.append(q)
                if q not in bank:
                    costs = Counter()
                    bank[q] = solve(W,legal,q,costs),costs
                tree,bill = bank[q]
                c.update(bill)
                if tree or arm=="first" or len(used)==8:
                    break
        result[arm] = [used,c,tree]
    return result


def acquire(mode):
    code,old,reader = load()
    require(reader==READER,"reader")
    gen = topology()
    rows = []
    for i in PANEL:
        wire,y,W = task(gen,i)
        rows.append([y,len(W),propose(W,set(wire),i,code,old)])
        if i%8==7:
            print("planned",i+1,flush=True)
    seal("forecast62",dict(reader=reader,inputs=input_files(),rows=rows),mode)

def grade(mode):
    plans,key = fetch("forecast62")
    require(plans["inputs"]==input_files() and plans["reader"]==READER,"drift")
    totals = {a:Counter() for a in ARMS}
    work = {a:Counter() for a in ARMS}
    scores = []
    gen = topology()
    for i,(y,h,rows) in zip(PANEL,plans["rows"],strict=True):
        wire,bits,W = task(gen,i)
        require(y==bits and len(W)==h and set(rows)==set(ARMS),"dropped cases")
        tests = [{j for j in range(N) if q>>j&1} for q in wire[:M]]
        ref = [encode(s) for s in interventions(N,K)
               if all(len(q.intersection(s))%2==(y>>j&1) for j,q in enumerate(tests))]
        require(ref==W,"worlds")
        legal = {encode(p) for p in combinations(range(N),3)}-set(wire)
        result = {}
        for arm,(tried,c,tree) in rows.items():
            binary = arm in ("four","five")
            d = 5 if arm=="five" else 4
            require(len(tried)<=8 and (not tree or binary or tree[0]==tried[-1]),"budget")
            bill = simulate(tree,W,{w:w for w in W},legal,
                            "binary" if binary else "relative",d) if tree else {}
            solved = int(tree is not None)
            require(not solved or (bill["won"]==h and h<=(2**d if binary else 36)),"certificate")
            result[arm] = dict(solved=solved,bill=bill)
            totals[arm].update(n=1,solved=solved,beyond=solved*int(h>16),first=solved*int(len(tried)==1),
                               attempts=len(tried),possible=h,opened=M,enumerated=sum(comb(N,j) for j in range(K+1)))
            totals[arm].update(bill)
            work[arm].update(c)
        require(rows["first"][0]==rows["learn"][0][:1] and
                result["first"]["solved"]<=result["learn"]["solved"],"first root")
        scores.append([h,result])
    pairs = {}
    for arm in ARMS:
        c = Counter()
        for h,s in scores:
            a,b = s["learn"],s[arm]
            c.update(won=int(a["solved"]>b["solved"]),lost=int(a["solved"]<b["solved"]))
            if a["solved"] and b["solved"]:
                c.update(both=1,worlds=h,data=a["bill"]["data"],other=b["bill"]["data"])
        pairs[arm] = c
        print(arm,dict(totals[arm]),dict(c),flush=True)
    gates = dict(transfer=totals["learn"]["solved"]>=totals["five"]["solved"],
                 reopen=pairs["first"]["won"]>0,
                 advantage=all(pairs[a]["won"]>pairs[a]["lost"] and
                               pairs[a]["data"]<=pairs[a]["other"] for a in ("fixed","address","random","lex")))
    print("gates",gates)
    seal("transfer62",dict(source=key,scores=scores,totals=totals,work=work,pairs=pairs,gates=gates),mode)


if __name__=="__main__":
    require(sys.argv[1:] in (["check"],["record"]),"mode")
    acquire(sys.argv[1])
    grade(sys.argv[1])

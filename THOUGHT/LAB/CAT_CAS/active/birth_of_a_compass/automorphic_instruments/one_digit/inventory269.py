"""How much does knowing the whole inventory help on the same two log times?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
from math import prod
from itertools import permutations
from peel227 import save,mode,encoded,need
from grade254 import load


def count(allowed):
    # Number columns by the known diagonal matching for this diagnostic.
    # Every edge of a different perfect matching is on a directed cycle.
    n=len(allowed)
    need(all(i in s for i,s in enumerate(allowed)),"Missing reference")
    reach=[set(s) for s in allowed]
    for i in range(n):
        for s in reach:
            if i in s:
                s.update(reach[i])
    blocks=[]
    used=set()
    for i in range(n):
        if i in used:
            continue
        b=sorted(j for j in reach[i] if i in reach[j])
        need(len(b)<=6 and i in b and not set(b)&used,"Component")
        used.update(b)
        choices=[list(p) for p in permutations(b)
                 if all(j in allowed[k] for k,j in zip(b,p,strict=True))]
        need(choices and (len(choices)>1 or len(b)==1),"Cycles")
        blocks.append(dict(rows=b,choices=choices))
    need(len(used)==n,"Coverage")
    return dict(single=sum(len(s)==1 for s in allowed),wrong=sum(len(s)-1 for s in allowed),
                forced=sum(len(t["rows"])==1 for t in blocks),
                alternatives=prod(len(t["choices"]) for t in blocks),
                nontrivial=[t for t in blocks if len(t["rows"])>1])


def run():
    g=load("grade269.json")
    controls=g["controls"]["contrast"]
    out={}
    for key in ("finite","infinite"):
        model=g[key]["bounds"]
        allowed=[[j for j,(x,y) in enumerate(controls) if x<=b and y>=a] for a,b in model]
        # Independent count via a perfect matching recurrence in increasing interval order.
        order=sorted(range(len(model)),key=lambda i:model[i][1])
        future=[set().union(*(allowed[j] for j in order[k:])) for k in range(len(order)+1)]
        states={frozenset():1}
        for k,i in enumerate(order):
            new={}
            for used,ways in states.items():
                for j in allowed[i]:
                    if j in used:
                        continue
                    nxt=used|{j}
                    if future[k]-future[k+1]<=nxt:
                        state=nxt&future[k+1]
                        new[state]=new.get(state,0)+ways
            states=new
        t=count(allowed)
        need(states=={frozenset():t["alternatives"]},"Disagreement")
        out[key]=t
    return out


if __name__=="__main__":
    result=run()
    for k,t in result.items():
        print(k,{n:x for n,x in t.items() if n!="nontrivial"},t["nontrivial"][0])
    save("inventory269.json",encoded(result),mode())

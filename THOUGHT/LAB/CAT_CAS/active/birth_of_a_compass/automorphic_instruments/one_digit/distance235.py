"""Enumerate the mirror distances of all registered triples and check the threshold margins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh distance235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from fractions import Fraction as Q
from itertools import permutations

from bound235 import load,pins
from order212 import engine
from cover210 import proof as arithmetic
from prove210 import le
from peel227 import need,mode,encoded,save

SRC = ("bound235.json","blind235.json","grade235.json","read235.py","bound235.py",
       "theory194.py","verify188.py","cover210.py","order212.py","prove210.py","distance235.py")


def properties(a,b):
    # Six possible row assignments of the exact triple to its reflection.
    pts = [(a,0),(0,b),(-a,-b)]
    costs = [max(abs(u+v) for x,y in zip(pts,p) for u,v in zip(x,y))
             for p in permutations(pts)]
    need(sorted(costs)==sorted([2*max(a,b)]*2+[max(a,b)]*2+[2*a,2*b]),"Assignment costs")
    return min(costs)


def run(write):
    src = pins(*SRC)
    e = engine()
    d,b,g = [load(k) for k in SRC[:3]]
    tx = sum(a["x"]["high"]["ceiling"]*10**6 for a in d["readers"])
    clauses = []
    study = []
    for j in range(3):
        ty = sum(a["y"][j]["cap"] for a in d["readers"])
        results = []
        for i,r in enumerate(g["references"]):
            ends = [sorted(map(abs,r[k][k])) for k in (0,1)]
            rates = [properties(Q(x,tx),Q(y,ty)) for x,y in zip(*ends)]
            claim = rates[0]>2
            need(claim or rates[1]<=2,"Straddling")
            if claim:
                need(all([z["joint"] for z in group["triple"][i]]==[1,-1]
                         for group in b["results"].values()),"Missing guaranteed case")
            results.append([claim,*(int(v*10**9) for v in rates)])
        above = min(x[1] for x in results if x[0])
        below = max(x[2] for x in results if not x[0])+1
        need(above>2*10**9>=below,"Rounded edge")
        clauses.extend([le(Q(2*10**9),Q(above),True),le(Q(below),Q(2*10**9),False)])
        study.append(dict(tx=tx,ty=ty,forced=sum(v[0] for v in results),
                          upper=below,lower=above,table=results))
    proof = arithmetic({"gap":clauses})
    print([(row["forced"],row["lower"],row["upper"]) for row in study],proof["status"])
    need(e==engine(),"FormalGen changed")
    save("distance235.json",encoded(dict(inputs=src,engine=e,groups=study,scale=10**9,
         proof=proof,scope="Six integer boundary comparisons only. The assignment enumeration "
         "and scalar ambiguity argument are separate from Lean.")),write)


if __name__=="__main__":
    run(mode())

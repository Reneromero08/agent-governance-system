"""Post-seal test of the residual counts. Include an edge-only negative control.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B sparse77.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
import json
from collections import Counter
from itertools import combinations
from hashlib import sha256
import numpy as np
from waves77 import banks,present,intervals,packets,HERE
from ask77 import canonical
from grade77 import score,forced


def classes(n,edges):
    # Only positive residuals take part. Carry the recovered identity
    # propagation rule on this much smaller relation.
    labels = list(range(n))
    while True:
        changed = False
        for i,j in edges:
            a,b = labels[i],labels[j]
            if a!=b:
                labels[i] = labels[j] = min(a,b)
                changed = True
        if not changed:
            return canonical(labels)


def demand(info,cut):
    d = np.bitwise_count(info)
    i,j = np.where(np.triu(d<=cut,1))
    return {(x,y):cut+1-int(d[x,y]) for x,y in zip(i.tolist(),j.tolist(),strict=True)}


def advance(old,lo,hi,k):
    new = {}
    for (x,y),r in old.items():
        value = r - int(hi[x,k]<lo[y,k] or hi[y,k]<lo[x,k])
        if value:
            new[x,y] = value
    return new


def audit():
    raw = (HERE/"wave_questions77.json").read_bytes()
    assert sha256(raw).hexdigest()=="3952bb4da661eac628cb66776b9c7396644dc056fb8085b15dbd77e012b86507"
    items = json.loads(raw)["items"]
    labels = {(p["name"],p["m"]):p["plan"]["question"] for p in items}
    a,b,c,e = packets()[0]["fit"]["program"]
    assert (a,b,c,e)==(2,1,8,1)
    f = 1
    cut = a*f+(b-1)
    for name,m,order,lo,hi in present(banks()):
        if m!=8:
            continue
        n = len(order)
        names = [(i,) for i in range(1,77)] + list(combinations(range(1,77),2))
        old = demand(intervals(lo[:,:6],hi[:,:6]),cut)
        turns = {}
        print(name,"old costs",dict(Counter(old.values())))
        for add in [(),(6,),(7,),(6,7),(7,6)]:
            edges = old
            checks = 0
            for k in add:
                checks += len(edges)
                edges = advance(edges,lo,hi,k)
            q = classes(n,edges)
            if len(add)<2 or add==(6,7):
                # Recompute the whole problem for the independent audit only.
                indices = list(range(6))+list(add)
                full = intervals(lo[:,indices],hi[:,indices])
                assert demand(full,cut)==edges
                assert q==canonical(forced(n,np.bitwise_count(full)<=cut))
            if len(add)!=1:
                assert q==labels[name,6+len(add)]
            sizes = Counter(q)
            print("append",add,"comparisons",checks,"links",len(edges),"answers",len(sizes),
                  "exact",sum(v==1 for v in sizes.values()),"retained",score(q))
            turns[add] = edges
        assert turns[6,7]==turns[7,6]
        final = turns[6,7]
        wrong = {(x,y):1 for x,y in old}
        for k in (6,7):
            wrong = advance(wrong,lo,hi,k)
        q = classes(n,wrong)
        print("one-hit shortcut",len(wrong),"links",
              sum(q[x]!=q[y] for x,y in final),"unsafe splits on direct edges")
        # With a separate one-fault allowance in each block, the two
        # added settings cannot remove any edge. Neither can their
        # best standalone stable message.
        assert (np.bitwise_count(intervals(lo[:,6:],hi[:,6:]))<=2).all()
        exact = labels[name,8]
        for z,count in Counter(exact).items():
            if count==3:
                triple = [i for i,x in enumerate(exact) if x==z]
                print("three",[(names[order[i]],names[order[j]],int(full[i,j]).bit_count())
                               for i,j in combinations(triple,2)])


if __name__=="__main__":
    audit()

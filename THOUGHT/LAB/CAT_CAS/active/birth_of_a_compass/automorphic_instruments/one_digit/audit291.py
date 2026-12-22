"""Check the order theorem, gain obstruction and reported scores independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit291.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn relative invariants before seeing any collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: fixed catalogue with synthetic calibration and spatial intervals
"""
from collections import Counter,defaultdict
from itertools import combinations, permutations, product
import json
from pathlib import Path

from design282 import check, pin, save
from propose291 import catalog, SLOTS


def sgn(x):
    return (x>0)-(x<0)


def geometry(d):
    # In increasing magnitude order, rank the six unsigned products.
    i,j,k = sorted(range(3),key=lambda t:abs(d[t]))
    a,b,c = [abs(d[t]) for t in (i,j,k)]
    check(0<a<b<c and a*c!=b*b,"nongeneric contrast")
    raw = [d[u]*d[v] for u,v in SLOTS]
    signs = tuple(map(sgn,raw[3:]))
    idx = lambda u,v:SLOTS.index(tuple(sorted((u,v))))
    left,right = idx(i,k),idx(j,j)
    middle = [left,right] if a*c<b*b else [right,left]
    order = [idx(i,i),idx(i,j),*middle,idx(j,k),idx(k,k)]
    signed = tuple([t for t in order[::-1] if raw[t]<0]+[t for t in order if raw[t]>0])
    check(signed==tuple(sorted(range(6),key=raw.__getitem__)),"product order")
    bend = sgn(a*c-b*b) if d[i]*d[k]>0 else 0
    return (signs,(i,j,k)),bend,signed


def count(contrasts):
    coarse,fine = defaultdict(set),defaultdict(set)
    collapse = {}
    for d in contrasts:
        key,bend,signed = geometry(d)
        coarse[key].add(signed)
        fine[key,bend].add(signed)
        # Independent positive axis gains 1/|d_i| erase all magnitude data.
        normalized = tuple((d[i]*d[j])//(abs(d[i])*abs(d[j])) for i,j in SLOTS)
        check(normalized==collapse.setdefault(key[0],normalized),"gain quotient")
    check(all(len(v)==1 for v in fine.values()),"sufficiency")
    return dict(rows=len(contrasts),signs=len(collapse),coarse=len(coarse),
                split=sum(len(v)>1 for v in coarse.values()),fine=len(fine),
                distinct_orders=len(set.union(*fine.values())))


def run():
    all_shapes = []
    for p in permutations(range(3)):
        for v in ((1,2,3),(1,2,5)):
            for s,t in product((-1,1),repeat=2):
                all_shapes.append(tuple(v[i]*j for i,j in zip(p,(1,s,t))))
    theory = count(all_shapes)
    check(theory["fine"]==theory["distinct_orders"]==36,"sharpness")
    mu = catalog()
    def delta(a,b):
        return tuple(u-v for u,v in zip(mu[a],mu[b],strict=True))
    census = count([delta(i,j) for i,j in combinations(range(76),2)])
    data = json.loads(Path("grade291.json").read_bytes())
    witness,tests = [],[]
    for m,p in enumerate(data["panels"]):
        rs = p["observations"]
        check(not any(r["errors"] for r in rs),"sign check")
        for r in rs:
            z = r["boxes"]
            i,j = r["op"]
            code = sum(2**t for t,(l,h) in enumerate(z) if not l<=0<=h)
            check(code==r["mask"] and r["word"]==code+64*int(z[i][0]-z[j][1]>0),"bit")
            if m==1 and r["key"]==[47,1,-1,-1]:
                a,b,c = delta(*r["pair"])
                witness.append(dict(b=r["pair"][1],op=[i,j],ratio=[a*b,c*c],mask=code,
                                    bit=r["word"]//64,margin=[z[i][0]-z[j][1],z[i][1]-z[j][0]]))
        if m<2:
            continue
        s = p["summary"]
        bins = defaultdict(list)
        for r in rs:
            bins[tuple(r["key"]),r["mask"]].append(r)
        for field,n in [("word",s["ordered"]),("plain",s["arms"]["balance"]),
                        ("sham",s["arms"]["sham"]),("mask",s["bare"])]:
            check(n==2*sum(a[field]==b[field] for g in bins.values()
                           for a,b in combinations(g,2)),"ordered rival count")
        check(s["floor"]==sum(min(u*(u-1)+(len(g)-u)*(len(g)-u-1)
                                 for u in range(len(g)+1)) for g in bins.values()),"ceiling")
        tests.append(dict(blocks=len(bins),larger_than_two=sum(len(g)>2 for g in bins.values()),
                         worst=max(map(len,bins.values()))))
    check(len(witness)==3,"witness")
    out = dict(source=pin("grade291.json"),theory=theory,gas=census,
               denominator=data["denominator"],witness=witness,tests=tests)
    print(out)
    save("audit291.json",out)


if __name__=="__main__":
    run()

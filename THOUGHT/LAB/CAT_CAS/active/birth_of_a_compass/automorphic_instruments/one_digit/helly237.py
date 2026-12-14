"""Search for a contradiction needing three jointly assigned strips.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh helly237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations,product
from bound235 import load,pins
from common236 import feasible
from rate237 import samples,choices,frames,vertices,axis
from read236 import UNIT
from peel227 import need,mode,save,encoded

TRIPLES = tuple(combinations(range(8),3))
SRC = ("helly237.py","rate237.py","repeat236.json","panel236.json","panel235.json",
       "bound236.json","bound235.json","read236.py","common236.py","witness236.py")


@lru_cache(maxsize=50000)
def check(box,u,v,w):
    if feasible(*box,(u,v,w)):
        return 0
    if all(feasible(*box,cols) for cols in combinations((u,v,w),2)):
        return 1
    return -1


def search(entry,opts,readers,pressure):
    rows,obs,_ = frames(entry,opts,readers,pressure,-1)
    blocked = set(TRIPLES)
    pairs = set()
    for r in rows.values():
        pc = [choices(r,z) for z in obs]
        for triple in tuple(sorted(blocked)):
            if not all(pc[k] for k in triple):
                continue
            for combo in product(*(pc[k] for k in triple)):
                status = [check(b,*u) for b,u in zip(r,zip(*combo),strict=True)]
                if min(status)<0:
                    continue
                if max(status)==0:
                    blocked.discard(triple)
                    break
                pairs.add(triple)
    # Require one choice of every discrete association to work for all pairs,
    # and rule out EVERY association with a simultaneous fit.
    return sorted(pairs & blocked)


def rational(points):
    return [[str(x),str(y)] for x,y in points]


def certificate(entry,opts,readers,triple):
    out = []
    for sign in (1,-1):
        rect,obs,_ = frames(entry,opts,readers,False,sign)
        need(len(rect)==1,"Ambiguous match")
        ((h,r),) = rect.items()
        cols = []
        for j in triple:
            (only,) = choices(r,obs[j])
            cols.append(only)
        rows = []
        for b,v in zip(r,zip(*cols),strict=True):
            singles = [vertices(b,(j,)) for j in v]
            pairs = [vertices(b,u) for u in combinations(v,2)]
            all_three = vertices(b,v)
            need(all(pairs),"Pair did not fit")
            shape = [axis(b,l) for l in v]
            intersection = [(max(x for x,y in z),min(y for x,y in z)) for z in zip(*shape)]
            need(all(l<=u for l,u in intersection),"Marginal separation")
            rows.append(dict(box=b,bands=v,singles=list(map(rational,singles)),
                             axis_overlap=rational(intersection),pairs=list(map(rational,pairs)),
                             joint=rational(all_three)))
        out.append(dict(sign=sign,match=h,rows=rows))
    need([bool(r["joint"]) for d in out for r in d["rows"]]==[True]*3+[False,True,True],
         "Unexpected failure pattern")
    r = out[1]["rows"][0]
    upper = max(Q(p[0]) for p in r["pairs"][0])
    lower = min(Q(p[0]) for p in r["pairs"][1])
    need(upper<lower,"No strict gap")
    return dict(orientations=out,upper=str(upper),lower=str(lower),gap=str(lower-upper))


def run(write):
    data,_ = samples()
    opts = load("bound236.json")["options"]
    readers = load("bound235.json")["readers"]
    hits = []
    for k,group in data.items():
        for pressure in (False,True):
            for i,r in enumerate(group):
                for triple in search(r,opts,readers,pressure):
                    hits.append((k,i,pressure,triple))
    need(hits==[("normal",12,False,(1,2,6))],"Changed retrospective scan")
    proof = certificate(data["normal"][12],opts,readers,(1,2,6))
    count = 2*sum(map(len,data.values()))*len(TRIPLES)
    save("helly237.json",encoded(dict(inputs=pins(*SRC),trials=count,hits=hits,proof=proof)),write)
    print(count,hits,float(Q(proof["gap"])))


if __name__=="__main__":
    run(mode())

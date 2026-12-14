"""Eliminate the continuous coordinates afresh, and check false pruning in real units.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh review238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from itertools import product,combinations
from functools import lru_cache
from collections import Counter
from flint import ctx

from ask238 import prefix_only
from common236 import feasible,overlap
from predict238 import P,components,vertices,mask,ticks,decode
from grade238 import identity
from pilot238 import prefix
from bound235 import pins,load
from read235 import UNIT,reverse
from peel227 import mode,need,encoded,save

SRC = ("review238.py","pilot238.json","bank238.json","grade238.json","grade238.py",
       "common236.py","predict238.py","ask238.py","witness236.py","bound235.json",
       "bound236.json","peel227.py","pilot238.py")


def band(d,v):
    return d["c"],(v-d["cap"])*UNIT,(v+d["cap"])*UNIT


def supports(base,paid,ds):
    a,x,y = base
    res = {}
    for s in (1,-1):
        for i,p in enumerate(P):
            for j,q in enumerate(P):
                def clip(b,l):
                    return overlap(b,l if s==1 else reverse(l))
                boxes = [(clip(x[r],a[t][0]),clip(y[p[r]],a[t][1])) for r,t in enumerate(q)]
                if not all(feasible(*b,()) for b in boxes):
                    continue
                allowed = []
                for k,z in paid:
                    v = [band(ds[k],u) for u in z]
                    allowed.append([tuple(v[t] for t in perm) for perm in P
                        if all(feasible(*b,(v[t],)) for b,t in zip(boxes,perm))])
                for cols in product(*allowed):
                    rows = tuple(zip(boxes,zip(*cols)))
                    if all(feasible(*b,h) for b,h in rows):
                        res.setdefault((s,i,j),[]).append(rows)
    return res


@lru_cache(maxsize=18000)
def ok(r,b):
    return feasible(*r[0],r[1]+(b,))


def possible(res,d,z,packet=None):
    bands = [band(d,v) for v in z]
    for key,cases in res.items():
        if packet is None:
            if any(all(ok(r,bands[t]) for r,t in zip(rows,p)) for rows in cases for p in P):
                yield key
        elif any(ok(rows[P[key[1]].index(packet)],bands[0]) for rows in cases):
            yield key


def real_boxes(worlds,d,s):
    def extent(r):
        u = [x*d["c"]+y*UNIT for x,y in vertices(*r)]
        return min(u),max(u)
    return {tuple(sorted(map(extent,r))) for k,r in worlds if k[0]==s}


def inside(a,b,e):
    # Stronger than inclusion in a union. Require a single covering
    # box and permutation per source box, on continuous clean projections.
    return all(any(all(v[t][0]-2*e<=l<=h<=v[t][1]+2*e for (l,h),t in zip(u,p))
                   for v in b for p in P) for u in a)


def separates(worlds,d,task,address=None):
    # Independent test of strict separation. A clash requires a whole
    # assignment of overlapping integer report intervals.
    by = {}
    for s in {key[0] for key,r in worlds}:
        for key,r in worlds:
            if key[0]!=s:
                continue
            def interval(t):
                z = [x*d["c"]+y*UNIT for x,y in vertices(*t)]
                l,h = min(z),max(z)
                return -(-l//1)-d["cap"],h//1+d["cap"]
            v = tuple(map(interval,r))
            u = tuple(sorted(v)) if address is None else (v[P[key[1]].index(address)],)
            by.setdefault(key[0 if task=="sign" else 1],set()).add(u)
    for a,b in combinations(by.values(),2):
        for u,v in product(a,b):
            for p in (P if address is None else ((0,),)):
                if all(max(l,v[t][0])<=min(h,v[t][1]) for (l,h),t in zip(u,p)):
                    return False
    return True


def run(write):
    ctx.threads,ctx.prec = 1,192
    pilot,cols,result = map(load,("pilot238.json","bank238.json","grade238.json"))
    readers,ds = load("bound235.json")["readers"],load("bound236.json")["options"]
    totals = Counter()
    real = []
    for k,group in pilot["rows"].items():
        task = "link" if k=="picard" else "sign"
        ids = [identity(k,i)[1] for i in range(len(group))]
        for name,calls in pilot["calls"][k].items():
            stress = name=="stress"
            for i,(row,h) in enumerate(zip(group,calls,strict=True)):
                base,paid = prefix_only(row,readers,ds,prefix(k),stress,False)
                res = supports(base,paid,ds)
                need(mask(res)==h["m"] and sum(map(len,res.values()))==h["n"],"Old masks")
                totals["prefixes"] += 1
                if "menu" not in h:
                    continue
                worlds = list(components(base,paid,ds))
                need(Counter(worlds)==Counter((l,w) for l in res for w in res[l]),"Geometry")
                v = result["outcomes"][k][name][i]
                for n,(j,c) in enumerate(zip(h["menu"],cols["bank"][k][i],strict=True)):
                    z = ticks(c,ds[j],stress)
                    label = decode(mask(possible(res,ds[j],z)),task)
                    need(bool(label)==bool(v["wins"][n]),"New mask")
                    totals["options"] += 1
                    claim = Q(h["scores"][n])>0
                    need(separates(worlds,ds[j],task)==claim,"Guarantee")
                    totals["guaranteed_options"] += int(claim)
                    if (k in ("balanced","faint") and not stress and label and
                            all(Q(v)==0 for v in h["tails"][n][:2])):
                        a,b = (real_boxes(worlds,ds[j],s) for s in (1,-1))
                        status = all(inside(u,w,ds[j]["cap"]) for u,w in ((a,b),(b,a)))
                        real.append([k,i,j,status])
                    if j==h["address"][0]:
                        _,u,g = h["address"]
                        t = ids[i]("z"+str(j)).index(ids[i]("y")[u])
                        answer = decode(mask(possible(res,ds[j],[z[t]],u)),task)
                        need(bool(answer)==bool(v["directed"]),"Packet")
                        need(separates(worlds,ds[j],task,u)==(Q(g)>0),"Packet guarantee")
                        totals["addressed"] += 1
            print(k,name,dict(totals),flush=True)
    print("Continuous containment",real)
    save("review238.json",encoded(dict(inputs=pins(*SRC),totals=totals,real=real)),write)


if __name__=="__main__":
    run(mode())

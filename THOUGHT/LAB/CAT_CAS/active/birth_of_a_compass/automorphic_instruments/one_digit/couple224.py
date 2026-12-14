"""Project out one common coefficient and compare it with independent errors on the same rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh couple224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from fractions import Fraction as Q
from itertools import combinations
from math import lcm
import json

from band224 import prior, require, options, path, scope
from normal220 import read

SRC = ("couple224.py","COUPLING224.md","trials224.py","normal220.py","trials.json")
T = Q(1,200000)
W = Q(3,50)
PAIRS = list(combinations(range(5),2))
SIZE = 1<<len(PAIRS)
MASKS = sorted(range(SIZE),key=lambda x:(x.bit_count(),x))


def strips(mx,e):
    # (a,b,c,h,mask) denotes |a + b*x + c*y| < h. Mask names
    # the optional difference tests. The original five rows are fixed.
    require(len(mx)==5 and e>0,"Five rows")
    independent = [(a,b,c,e+2*abs(d),0) for a,b,c,d in mx]
    coupled = list(independent)
    for k,(i,j) in enumerate(PAIRS):
        a,b,c,d = mx[i]
        u,v,w,f = mx[j]
        if d or f:
            coupled.append((f*a-d*u,f*b-d*v,f*c-d*w,e*(abs(d)+abs(f)),1<<k))
    return independent,coupled


def bounds(rows):
    # Eliminate x. Every resulting strict condition on y uses at
    # most two strips, even when one horizontal slope is zero.
    tests = [(a,c,h+2*abs(b),mask) for a,b,c,h,mask in rows]
    for (a,b,c,h,m),(u,v,w,k,n) in combinations(rows,2):
        if v or b:
            tests.append((v*a-b*u,v*c-b*w,abs(v)*h+abs(b)*k,m|n))
    bands = [(Q(-2),Q(2),0)]
    for a,c,h,m in tests:
        if not c:
            if abs(a)>=h:
                return None
        else:
            l,r = sorted(((-h-a)/c,(h-a)/c))
            bands.append((l,r,m))
    return bands


def vertices(rows):
    # Independent planar check, including box facets. Scale inequalities
    # to integers before taking determinants.
    sides = [(s,0,2) for s in (-1,1)]+[(0,s,2) for s in (-1,1)]
    for a,b,c,h,_ in rows:
        scale = lcm(*(q.denominator for q in (a,b,c,h)))
        for s in (-1,1):
            sides.append(tuple(int(q*scale) for q in (s*b,s*c,h-s*a)))
    out = set()
    for (b,c,h),(u,v,w) in combinations(sides,2):
        det = b*v-c*u
        if not det:
            continue
        x,y = h*v-c*w,b*w-h*u
        if det<0:
            det,x,y = -det,-x,-y
        if all(f*x+g*y<=k*det for f,g,k in sides):
            out.add((Q(x,det),Q(y,det)))
    return sorted(out)


def center(points):
    return tuple(sum(v)/len(v) for v in zip(*points,strict=True))


def strict(rows,w):
    x,y = w
    return max(abs(x),abs(y))<=2 and all(abs(a+b*x+c*y)<h for a,b,c,h,_ in rows)


def project(rows):
    bands = bounds(rows)
    lo = max((l for l,h,m in bands),default=Q(2)) if bands else Q(2)
    hi = min((h for l,h,m in bands),default=Q(-2)) if bands else Q(-2)
    poly = vertices(rows)
    ok = bool(poly) and strict(rows,center(poly))
    require(ok==(lo<hi),"Open feasibility disagrees with vertex centroid")
    if not ok:
        return dict(fits=False),[],[]
    require(lo==min(y for x,y in poly) and hi==max(y for x,y in poly),"Bounds disagree")
    return dict(fits=True,interval=list(map(str,(lo,hi))),width=str(hi-lo),
                narrow=hi-lo<=W,vertices=len(poly)),bands,poly


def difference(single,shared,poly):
    # A strict violation can be found near a maximizing vertex.
    # If equality alone prevents a fit, check the full maximizing face.
    u,v = center(poly)
    for a,b,c,h,m in shared[len(single):]:
        for sign in (-1,1):
            def margin(pt):
                return sign*(a+b*pt[0]+c*pt[1])-h
            peak = max(map(margin,poly))
            if peak<0:
                continue
            tip = center([pt for pt in poly if margin(pt)==peak])
            if peak==0:
                if not strict(single,tip):
                    continue
                w = tip
            else:
                alpha = peak/(2*(peak+abs(margin((u,v)))))
                w = tuple(t+alpha*(z-t) for t,z in zip(tip,(u,v),strict=True))
            require(strict(single,w) and not strict(shared,w) and margin(w)>=0,"No witness")
            return dict(x=str(w[0]),y=str(w[1]),pair=m.bit_length()-1,margin=str(margin(w)))
    return None


def menu(bands,interval):
    # A subset inherits precisely the bounds whose required bits it has.
    # Both optima must occur among those bounds to keep the projection.
    lo,hi = map(Q,interval)
    low = sorted({m for l,r,m in bands if l==lo})
    high = sorted({m for l,r,m in bands if r==hi})
    sufficient = [k for k in MASKS if any(m&k==m for m in low) and any(m&k==m for m in high)]
    best = sufficient[0].bit_count()
    winners = [m for m in sufficient if m.bit_count()==best]
    require(best<=4,"Two supports per endpoint")
    for k in winners:
        present = [(l,h) for l,h,m in bands if m&k==m]
        require(max(l for l,h in present)==lo and min(h for l,h in present)==hi,"Bad menu")
    return dict(lower=low,upper=high,minimal=winners,size=best,count=len(sufficient)),set(sufficient)


def trial(r):
    by = {"independent":[],"shared":[],"zero":[]}
    decisions = r["prediction"]
    m,allowed,witness = None,set(MASKS),None
    for j,q in enumerate(r["probes"][:3]):
        mx = [tuple(map(Q,t)) for t in q["controls"]]
        single,common = strips(mx,T)
        plain = [(a,b,c,T,0) for a,b,c,d in mx]
        projected = {}
        for k,z in (("zero",plain),("shared",common),("independent",single)):
            rec,edges,poly = project(z)
            by[k].append(rec)
            projected[k] = rec
            if j==0 and rec["fits"]:
                if k=="shared":
                    m,allowed = menu(edges,rec["interval"])
                    require(rec["interval"]==decisions["weights"]["41"]["interval"],"41 projection")
                if k=="independent":
                    witness = difference(single,common,poly)
        for k,key,n in (("zero","37+41",2),("shared","37+41+43",3)):
            error = read(q["controls"],q["results"][key],n)
            require((error<T)==projected[k]["fits"],"Disagreement with optimal residual")
        valid = [projected[k] for k in ("zero","shared","independent")]
        for a,b in zip(valid,valid[1:]):
            if a["fits"]:
                require(b["fits"],"Non-nested")
                l,h = map(Q,a["interval"])
                x,y = map(Q,b["interval"])
                require(x<=l<=h<=y,"Non-nested width")
    sharp = {k:(v[0]["fits"] and v[0]["narrow"] and not any(t["fits"] for t in v[1:]))
             for k,v in by.items()}
    a,b = by["independent"][0],by["shared"][0]
    wider = b["fits"] and Q(a["width"])>Q(b["width"])
    require(not wider or witness is not None,"Strict witness missing")
    return dict(packet=r["packet"],free=decisions["free"],cases=by,sharp=sharp,wider=wider,
                different=witness,unchanged=bool(witness and b["fits"] and b["narrow"]==a["narrow"]),menu=m),allowed

def summary(results):
    def score(k):
        return dict(centers=sum(r["cases"][k][0]["fits"] for r in results),
                    reject=sum(not any(t["fits"] for t in r["cases"][k][1:]) for r in results),
                    narrow=sum(r["cases"][k][0].get("narrow",False) for r in results),
                    sharp=sum(r["sharp"][k] for r in results))
    tally = {k:score(k) for k in ("zero","shared","independent")}
    wider = sum(r["wider"] for r in results)
    unchanged = sum(r["unchanged"] for r in results)
    return dict(n=len(results),arms=tally,wider=wider,unchanged=unchanged,
                tests=dict(wider=wider>0,loss=tally["independent"]["sharp"]<tally["shared"]["sharp"],
                           unchanged=unchanged>0) if results else None)


def run(args):
    prior.frozen("COUPLING224.md")
    if args.write:
        for k in ("reply_high","gauge","results","observer","evaluation"):
            require(not (prior.HERE/path(k+".json")).exists(),"Disclosures started")
    src = prior.pins(*SRC)
    trials = json.loads(prior.frozen(path("trials.json")))
    require(Q(trials["cutoff"])==T and trials["step"][0]==.0001,"Settings")
    rows = trials["rows"]
    require([r["packet"] for r in rows]==list(range(len(rows))),"Wrong order")
    cases = []
    all_masks = set(MASKS)
    for r in rows if args.write else reversed(rows):
        rec,sets = trial(r)
        cases.append(rec)
        all_masks &= sets
    cases.sort(key=lambda r:r["packet"])
    best = min(k.bit_count() for k in all_masks)
    shared = sorted(k for k in all_masks if k.bit_count()==best)
    for r,srcrow in zip(cases,rows,strict=True):
        if not r["menu"]:
            continue
        mx = [tuple(map(Q,t)) for t in srcrow["probes"][0]["controls"]]
        common = strips(mx,T)[1]
        for k in set(shared+r["menu"]["minimal"]):
            retained = [line for line in common if line[-1]&k==line[-1]]
            poly = vertices(retained)
            ends = [min(v[1] for v in poly),max(v[1] for v in poly)]
            require(list(map(str,ends))==r["cases"]["shared"][0]["interval"],"Compressed vertices")
    info = dict(all=summary(cases),free=summary([r for r in cases if r["free"]]))
    print(info,"common size",best,"menus",shared)
    prior.finish("coupling.json",src,args.write,summary=info,rows=cases,pairs=PAIRS,
                 common=dict(size=best,masks=shared),scope="Supplement on trial rows only. Weight 43 "
                 "is shared, independent across rows, or zero. Menus preserve only the closed range "
                 "at 41 on centers with strict fits. They are derived from all constraints.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))

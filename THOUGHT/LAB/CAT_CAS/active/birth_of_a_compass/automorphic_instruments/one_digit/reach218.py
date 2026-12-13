"""Predict single-weight interventions using only the registered guide and frozen uncertainty.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reach218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import isqrt

from band218 import check, committed, finish, options, pins, require
from gas_boxes208 import (ONE, ZERO, SITES, delta, factor, power_box, square_bounds, times, units)
from queue216 import merge
from shift212 import P, PROBES
from strategy218 import policies
from verify_shift212 import T

DATA = ("strategy","sparse","selection","queue","policy")
SRC = ("reach218.py","REACH218.md","gas_boxes208.py","queue216.py","strategy218.py","shift212.py",
       "verify_shift212.py",*(k+".json" for k in DATA))
BOX = (Q(-2),Q(2))


def mul(x,y):
    vals = [a*b for a in x for b in y]
    return min(vals),max(vals)


def dot(x,y):
    r,i = (mul(a,b) for a,b in zip(x,y,strict=True))
    return r[0]+i[0],r[1]+i[1]


def subtract(x,y,d=1,n=1):
    return d*x[0]-n*y[1],d*x[1]-n*y[0]


def sq(x):
    a,b = x
    return max(0,a,-b)**2,max(a*a,b*b)


def divide(x,y):
    require(y[0]>0,"Division by nonpositive curvature")
    values = [Q(a,b) for a in x for b in y]
    return min(values),max(values)


def roots(a,b,c):
    # The cross term in the real polynomial is 2*b*x. Denominators
    # are common. Integer square roots always round the enclosure out.
    if a[0]<=0:
        return "open",None,None
    l,h = subtract(sq(b),mul(a,c))
    if h<=0:
        return "empty",None,None
    s,t = isqrt(max(l,0)),isqrt(h)+1
    left = divide((-b[1]-t,-b[0]-s),a)
    right = divide((-b[1]+s,-b[0]+t),a)
    return "roots",(left[0],right[1]),(left[1],right[0]) if l>0 else None


def prepare(prefix,p):
    aff = []
    for g,site in zip(prefix,SITES,strict=True):
        # Check the entire design range for poles before clearing denominators.
        require(square_bounds(times(g,factor(p,units(*BOX),site)))[0]>0,"Pole")
        const = times(g,factor(p,(0,0),site))
        slope = times(g,delta((ZERO,ZERO),power_box(p,site)))
        aff.append((const,slope))
    return aff


def polynomial(a,b,z,t):
    c,d = (times(h,z) for h in b)
    v,w = delta(a[0],c),delta(a[1],d)
    scale,n = t.denominator**2,t.numerator**2
    return (subtract(square_bounds(w),square_bounds(d),scale,n),
            subtract(dot(v,w),dot(c,d),scale,n),
            subtract(square_bounds(v),square_bounds(c),scale,n))


def inputs(aff,targets,tols):
    require(len(tols)==7 and all(0<x<1 for x in tols),"Tolerance")
    return [polynomial(aff[0],b,tuple(units(Q(v),Q(v)) for v in target),t)
            for mesh in targets for b,target,t in zip(aff[1:],mesh,tols,strict=True)]


def sign(poly,x):
    # Bound the numerator after clearing the positive denominator x.denominator**2.
    u,v = x.numerator,x.denominator
    parts = [mul(z,(k,k)) for z,k in zip(poly,(u*u,2*u*v,v*v),strict=True)]
    return tuple(map(sum,zip(*parts,strict=True)))


def intersection(polys,box,inner):
    l,h = box
    if l>h:
        return dict(status="empty",reason="design",sites=[])
    if l==h:
        values = [sign(q,l) for q in polys]
        excluded = [j for j,(a,b) in enumerate(values) if a>=0]
        if excluded:
            return dict(status="empty",reason="point",sites=excluded)
        if all(b<0 for a,b in values):
            return dict(status="interval",bounds=[str(l),str(h)],sites=[])
        return dict(status="open")
    spans = []
    empty,miss = [],[]
    for j,q in enumerate(polys):
        name,broad,safe = roots(*q)
        if name=="open":
            return dict(status="open")
        if name=="empty":
            empty.append(j)
            continue
        if broad[0]>=h or broad[1]<=l:
            miss.append(j)
        spans.append((j,safe if inner else broad))
    if empty or miss:
        return dict(status="empty",reason="single",sites=empty+miss)
    if any(b is None for j,b in spans):
        return dict(status="open")
    low = max(l,max(b[0] for _,b in spans))
    high = min(h,min(b[1] for _,b in spans))
    left = [j for j,b in spans if b[0]==low]
    right = [j for j,b in spans if b[1]==high]
    if low>=high:
        if inner:
            return dict(status="open")
        require(left and right and not set(left)&set(right),"Expected conflicting sites")
        return dict(status="empty",reason="pair",sites=[left,right],bounds=list(map(str,(low,high))))
    return dict(status="interval",bounds=list(map(str,(low,high))),sites=[left,right])


def predict(small,big,x,box=BOX):
    inner = intersection(small,box,True)
    outer = intersection(big,box,False)
    out = dict(inner=inner,outer=outer)
    if inner["status"]=="interval":
        a,b = map(Q,inner["bounds"])
        pad = min(Q(1,10**6),(b-a)/4)
        v = min(b-pad,max(a+pad,x))
        require(box[0]<=v<=box[1] and all(sign(q,v)[1]<0 for q in small+big)
                and outer["status"]!="empty","Uncertified proposal")
        return dict(**out,status="pass",value=str(v),change=str(abs(v-x)))
    return dict(**out,status="fail" if outer["status"]=="empty" else "open")


def prefixes(weights):
    bank = [ONE]*8
    for p,x in zip(P[:P.index(163)+1],weights[:P.index(163)+1],strict=True):
        if p in PROBES:
            yield p,Q(x),prepare(bank,p)
        bank = [times(v,factor(p,units(Q(x),Q(x)),s)) for s,v in zip(SITES,bank,strict=True)]


def read():
    data = {k:check(k+".json") for k in DATA}
    s,c = data["sparse"]["rows"],data["selection"]["rows"]
    arms = data["strategy"]["arms"]
    for v in (data["queue"],arms["midpoint"]):
        s,c = merge(v,s,c)
    return list(zip(s,policies(data,arms,"midpoint"),strict=True))


def verdict(menu):
    states = {r["status"] for r in menu.values()}
    return "pass" if "pass" in states else "fail" if states=={"fail"} else "open"


def forecast(s,policy):
    i = s["packet"]
    require(i==policy["packet"] and policy["abstained"]==s["abstained"],"Packet order")
    if s["abstained"]:
        return dict(packet=i,abstained=True)
    targets = [s["forecasts"]["primary"]]
    rr = list(map(Q,policy["disks"]["radii"]))
    lower,upper = ([T+u*(1+T)*r for r in rr] for u in (-1,1))
    require(min(lower)>0,"Nonpositive sufficient radius")
    menu = {}
    for p,x,aff in prefixes(s["fit"]["weights"]):
        menu[str(p)] = predict(inputs(aff,targets,lower),inputs(aff,targets,upper),x)
    require(tuple(map(int,menu))==PROBES,"Endpoint count")
    original = policy["disks"]["site"]["menu"]
    options = [(Q(y["change"]),int(k)) for k,y in menu.items() if y["status"]=="pass"]
    chosen = min(options)[1] if options and original=="fail" else None
    return dict(packet=i,abstained=False,menu=menu,original=original,reachable=verdict(menu),chosen=chosen)


def run(write):
    committed(*DATA)
    src = pins(*SRC)
    cases = read()
    rows = [forecast(*item) for item in (cases if write else reversed(cases))]
    if not write:
        rows.reverse()
    active = [v for v in rows if not v["abstained"]]
    summary = dict(rows=dict(Counter(v["reachable"] for v in active)),
                   endpoints=dict(Counter(t["status"] for v in active for t in v["menu"].values())),
                   rescues=[[r["packet"],r["chosen"]] for r in active if r["chosen"] is not None])
    print("Predicted",summary,flush=True)
    finish("reach.json",src,write,rows=rows,summary=summary,
           scope="Exploratory. Only the initial site-excluded packets can receive one new product. "
                 "Each candidate releases its own last weight over [-2,2]. No reference inputs. "
                 "Conditional on the guide radii. Indices are zero-based in site order.")


if __name__=="__main__":
    run(options(__doc__).write)

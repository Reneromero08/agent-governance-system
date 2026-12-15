"""Check purchased packets, depth requirements and reachable errors for the three grids.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
import json
from pathlib import Path
from math import ceil
from cube254 import attack_basis,cost_grade,lookup,ARM
from grade252 import score
from grade254 import check,load
from collect255 import PATTERNS,GRIDS,packets,borrow,signs,disturb
from observer255 import (N,P,METHODS,POLICIES,Instrument,point,decide,TIERS,
                         NOISE,U,F,MARGIN,BUDGET,root)
from sample242 import seeds
from peel227 import lock,need,save,encoded,digest,mode
from coverage253 import lower_transport
from transfer252 import mul

TICK = F(1,U)
BASE = "selected.margin"
REFS = ("cosine255_0.json","cosine255_1.json")
FILES = ("cosine255.py","cube254.py","observer255.py","collect255.py","grade252.py",
         "grade254.py","coverage253.py","sealed255.json","prices255.json","precision252.py",
         "cosine254_0.json","cosine254_1.json",*GRIDS.values(),*REFS)


def references():
    old = {r["id"]:r for i in (0,1) for r in load(f"cosine254_{i}.json")["rows"]}
    table = {}
    for name in REFS:
        batch = load(name)
        check(batch["inputs"])
        check(batch["seals"])
        need(batch["modes"]==[[2,1],[4,3],[7,2],[12,11],[16,3]],"Directions")
        for r in batch["rows"]:
            i = r["id"]
            need(i not in table and old[i]["seed"]==r["seed"],"Different level")
            for k in ("coefficients","anchor"):
                def values(z):
                    return z[k][:2] if k=="coefficients" else [z[k]]
                for (a,b),(c,d) in zip(values(old[i]),values(r),strict=True):
                    need(max(a,c)<=min(b,d),"Anchor changed")
            for boxes in r["inputs_to_intersection"]:
                for (u,v),(x,y) in zip(r["weights"],boxes,strict=True):
                    need(x<=u<=v<=y,"Lost reference")
            table[i] = r
    need(len(table)==76 and [table[i]["seed"] for i in range(76)]==seeds(),"Scope")
    return [table[i]["weights"] for i in range(76)]


def limits(r):
    # Bound the gradient of the final pair at every possible pilot.
    # All absolute values below are rational and rounded roots go outward.
    S,_,H,_ = r.z
    a,_,f,g = r.errors
    s0,u0 = NOISE*a,NOISE*f
    lo = r.rad-2*NOISE*r.gap_slope-s0**2
    hi = r.rad+2*NOISE*r.gap_slope
    need(lo>0,"Singular pilot")
    xl,xh = root(lo)[0],root(hi)[1]
    need(xl>0,"Collapsed pilot")
    k0 = r.gap_slope+s0*a
    maxH = abs(H)+u0
    maxS = abs(S)+s0
    v = mul((H-u0,H+u0),(1/xh,1/xl))
    dv = max(abs(t-H/r.X) for t in v)
    diff = max(xh-r.X,r.X-xl)
    # Change of L1 norm cannot exceed L1 norm of changed row.
    T = abs(r.l/(r.h*r.k))*(u0*a+s0*f)
    Y = (diff*f+dv*r.gap_slope+maxH/xl*s0*a)/abs(r.h)
    delta = (T+Y)/2
    minimum = max(F(0),max(r.slopes)-delta)
    maximum = max(r.slopes)+delta

    def allowance(n):
        es,ef = n*a,n*f
        shift = 2*n*k0+es**2
        if lo<=shift:
            return None
        # The radius routine uses two rounded outer roots and a floored
        # center. Two last-place units dominate their separation error.
        dx = shift/(xl+root(lo-shift)[0])+2*TICK
        rem = (2*xh*TICK+TICK**2+es**2+dx**2)/(2*xl)+TICK
        nonlinear = (abs(r.l/r.k)*es*ef/abs(r.h)+maxH/abs(r.h)*rem+
                     dx*ef/abs(r.h)+TICK)/2
        return maximum*n+nonlinear

    def transported(n):
        # Worst case of the more conservative policy at the largest depth.
        lower,upper = lo-2*NOISE*k0-s0**2,hi+2*NOISE*k0
        shift = 2*(k0+s0*a)*n+(n*a)**2
        if lower<=shift:
            return None
        dx = shift/(root(lower)[0]+root(lower-shift)[0])+TICK
        dt = (n*g+abs(r.l/r.h)*((maxS+s0)*n*f+(maxH+u0)*n*a+n*n*a*f))/abs(r.k)
        dy = (root(upper)[1]*n*f+(maxH+u0+n*f)*dx)/abs(r.h)
        return (dt+dy)/2+TICK

    res = {}
    for name,threshold in (("margin",MARGIN),("raw",F(3,100))):
        first,last = None,None
        for b in TIERS:
            n = F(NOISE,2**b)
            if first is None and minimum*n<=threshold:
                first = b
            sup = allowance(n)
            if sup is not None and sup<=threshold:
                last = b
                break
        need(first is None or last is None or first<=last,"Envelope order")
        res[name] = [first,last]
    # If selected, transport is sufficient whenever the clean bias reserve
    # is valid. Check separately that no allowed pilot can force abstention.
    t = next((b for b in TIERS if (v:=transported(F(NOISE,2**b))) is not None
              and v<=BUDGET),None)
    res["transport_max"] = t
    res["gap"] = [xl*U//1,ceil(xh*U)]
    return res



def prices(r):
    # If the anchor can collapse, retain all possible choices as an
    # outer range and decline a universal pass.
    if r.rad<=2*NOISE*r.gap_slope+(NOISE*r.errors[0])**2:
        return {k:[0,None] for k in POLICIES}
    a = limits(r)
    floor = next((b for b in TIERS if (z:=lower_transport(r,b)) is not None and z<=BUDGET),None)
    out = {k:a[k] for k in ("raw","margin")}
    lo,hi = floor,a["transport_max"]
    out["transport"] = [lo,hi]
    out["switch"] = [0 if a["raw"][0]==0 else lo,0 if a["raw"][1]==0 else hi]
    return out


def certify(x,ref,r):
    vec = attack_basis(r)
    tests = []
    for b in TIERS:
        if r.bound(b) is None:
            tests.append(dict(state="open"))
            continue
        v = cost_grade(r,vec,b,ref)
        w = v["witness"]
        delta = w["sign"]*F(NOISE,2**b)
        t = vec[ARM.index(w["direction"])]
        tape = [u+delta*s for u,s in zip(x,t,strict=True)]
        y = [u-tape[0] for u in tape]
        need(point(y,P,r.method)==w["pair"],"Attack mismatch")
        if b==0 and v["state"]=="miss":
            need(all(t.denominator==1 for t in y),"Nonintegral depth-zero witness")
            v["reprice"] = decide(list(map(int,y)),r.method)
        tests.append(v)
        if v["state"]=="pass":
            break
    low = max([0]+[i+1 for i,v in enumerate(tests) if v["state"]=="miss"])
    high = len(tests)-1 if tests[-1]["state"]=="pass" else None
    return dict(lower=low,upper=high,tiers=tests)


def panel():
    data = load("sealed255.json")
    check(data["inputs"])
    book = load("prices255.json")["rows"]
    refs = references()
    out = []
    need(len(book)==len(data["rows"])==1140,"Trial count")
    for entry,b,t in zip(packets(),book,data["rows"],strict=True):
        m,i,pat,x,first = entry
        need((m,i,pat)==(t["method"],t["id"],t["pattern"]),"Identity")
        need(m==b["method"] and digest(encoded(first))==t["pilot"]==b["tape"],"Pilot")
        ref = refs[i]
        if pat=="random":
            center = point(x,P,m)
            if center is None:
                cost = dict(lower=0,upper=None,tiers=[])
                span = {k:[0,None] for k in POLICIES}
            else:
                r = Instrument(x,P,m)
                cost = certify(x,ref,r)
                span = prices(r)
            out.append(dict(method=m,id=i,ref=ref,clean=score(center,ref),
                            cost=cost,prices=span,trials={}))
        w = out[-1]
        need(w["id"]==i and w["method"]==m,"Grouped")
        trial = w["trials"][pat] = {}
        for label,ticket in t["trial"].items():
            d = int(label)
            y = first if d==0 else disturb(x,signs("final/"+str(i)+"/"+pat),d)
            need(ticket==dict(readings=N*(1+int(d>0)),extra=N*d,**borrow(y,m)),"Paid tape")
        for k in POLICIES:
            d = b[k]
            lo,hi = span[k]
            if d is None:
                need(hi is None,"Unexpected refusal")
                pair = None
            else:
                need(lo is not None and lo<=d and (hi is None or d<=hi),"Outside pilot bounds")
                pair = t["trial"][str(d)]["pair"]
            actual,proof = score(pair,ref)["state"],lookup(cost,d)
            need(proof!="pass" or actual=="pass","Safety contradiction")
            trial[k] = dict(depth=d,pair=pair,actual=actual,robust=proof)
    for j,w in enumerate(out):
        need(tuple(w["trials"])==PATTERNS,"Trial patterns")
        c = w["cost"]
        w["safety"] = {}
        for k in POLICIES:
            values = [v[k] for v in w["trials"].values()]
            fail = any(v["actual"]=="miss" or
                       (v["depth"] and v["robust"]=="miss") for v in values)
            if c["tiers"] and c["tiers"][0].get("reprice",{}).get(k)==0:
                fail = True
            lo,hi = w["prices"][k]
            ok = hi is not None and lookup(c,lo)=="pass"
            need(not (ok and fail),"Inconsistent guarantee")
            w["safety"][k] = "pass" if ok else "miss" if fail else "open"
        v = w["trials"]["random"]["margin"]["pair"]
        adj = out[j-j%76+(j+1)%76]
        need(adj["method"]==w["method"],"Shift control")
        w["reverse"] = score(v[::-1] if v else None,w["ref"])
        w["shift"] = score(adj["trials"]["random"]["margin"]["pair"],w["ref"])
    return out


def summary(items):
    result = {}
    for m in METHODS:
        rows = [w for w in items if w["method"]==m]
        costs = [w["cost"] for w in rows]
        trials = {}
        for pat in PATTERNS:
            trials[pat] = {}
            for k in POLICIES:
                v = [w["trials"][pat][k] for w in rows]
                depth = [z["depth"] for z in v]
                trials[pat][k] = dict(
                    actual=Counter(z["actual"] for z in v),robust=Counter(z["robust"] for z in v),
                    depths=Counter(map(str,depth)),bits=N*sum(d or 0 for d in depth),
                    readings=N*(len(v)+sum(bool(d) for d in depth)),
                    exact=sum(c["lower"]==c["upper"]==d for c,d in zip(costs,depth,strict=True)
                              if d is not None))
        result[m] = dict(
            trials=trials,clean=Counter(w["clean"]["state"] for w in rows),
            worst=max(w["clean"].get("worst",0) for w in rows),
            breaks=[w["id"] for w in rows if w["clean"].get("worst",U)>4*U//1000],
            reverse=Counter(w["reverse"]["state"] for w in rows),
            shift=Counter(w["shift"]["state"] for w in rows),
            fixed=[Counter(lookup(c,d) for c in costs) for d in TIERS],
            safety={k:Counter(v["safety"][k] for v in rows) for k in POLICIES},
            floor=sum(c["lower"] for c in costs),ceiling=sum(c["upper"] for c in costs)
                if all(c["upper"] is not None for c in costs) else None)
    return result


if __name__=="__main__":
    write = mode()
    z = {f:digest(lock(f)) for f in FILES}
    z["grade255.py"] = digest(Path(__file__).read_bytes())
    rows = panel()
    totals = summary(rows)
    for m,rec in totals.items():
        print(m,rec["trials"]["random"]["margin"],rec["safety"]["margin"],
              rec["clean"],rec["worst"],rec["floor"],rec["ceiling"])
    save("grades255.json",encoded(dict(inputs=z,rows=rows,summary=totals,
        earlier=summary([r for r in rows if r["id"]<43]),
        later=summary([r for r in rows if r["id"]>=43]))),write)

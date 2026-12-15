"""Follow the frozen refinement requests and independently recertify the fine maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fine262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from flint import arb,acb_poly
from grade254 import load,check
from contour260 import X0,Y0,Q,series,point
from prices261 import Budget,GAMMA
from posterior260 import N,U,tapes
from pilot262 import charge,CAP
from disk262 import TARGETS,NM,choice,PAD
from scout262 import find
from peel227 import need,save,encoded,mode,digest,lock

SRC = ("PLAN262.md","scout262.json","centroid262.json","fine262.py","pilot262.json",
       "disk262.py","scout262.py","pilot262.py","posterior260.py","posterior260.json",
       "pack262.json","thin258.json","prices261.py","grade254.py","contour260.py")
T = 10**12
MICRO = T//NM


def proxy(p,g):
    # The proxy root belongs to the forecast disk provided its micro
    # enclosure fits. No location or count from the final grader enters.
    if g["match"] is None or g["count"]!=1:
        return None
    u,v = g["center"]
    c = complex(u/Q-float(X0),v/Q-float(Y0))
    a = np.array([complex(z) for z in p.coeffs()])
    b = a[1:]*np.arange(1,len(a))
    value = np.polynomial.polynomial.polyval
    for _ in range(12):
        slope = value(c,b)
        if abs(slope)<1e-12 or abs(c)>=7:
            return None
        c -= value(c,a)/slope
    x,y = round((c.real+float(X0))*T),round((c.imag+float(Y0))*T)
    w = point(F(x,T)-X0,F(y,T)-Y0)
    local = p(acb_poly([w,1]))
    h = arb(MICRO)/T
    error = arb(0)
    for q in reversed(local.coeffs()[2:]):
        error = abs(q)+h*error
    if not h*abs(local[1])>abs(local[0])+h*h*error:
        return None
    outer = g["profile"][g["match"]["outer"]]["radius"]
    if (x-u*(T//Q))**2+(y-v*(T//Q))**2>=(outer*(T//Q)-MICRO)**2:
        return None
    need(PAD>=1,"No enclosure allowance")
    return [x,y]


def refine(g,p,fresh):
    z = proxy(p,g)
    # Identity comes from containment in a certified larger disk, not
    # a closest-point guess. Do not ask the grader to match the roots.
    u,v = g["center"]
    R = g["profile"][-1]["radius"]
    def inside(q):
        i,j = q["center"]
        return q["inner"]<R and (i-u)**2+(j-v)**2<(R-q["inner"])**2
    links = [i for i,q in enumerate(fresh) if inside(q)]
    need(len(links)<=1 and g["count"]==1,"Expected archived singleton")
    old = g["inner"]*1000
    forecast = choice(g)
    realized = forecast if z else old
    fine = fresh[links[0]]["inner"]*1000 if links else None
    return dict(proxy=z,was=old,forecast=forecast,realized=realized,
                index=links[0] if links else None,fine=fine)


def run():
    # Open the fine tape only after both predictions are bound to HEAD.
    pilot,scout,mid = map(load,("pilot262.json","scout262.json","centroid262.json"))
    for result in (pilot,scout,mid):
        check(result["inputs"])
    packed = load("pack262.json")
    data = load("posterior260.json")
    check(data["inputs"])
    a = tapes()
    need(data["restored"] and digest(a.tobytes())==data["before"],"Fine binding")
    width = packed["width"]
    coarse = (a+width//2)//width*width
    need(digest(coarse.tobytes())==packed["coarse"],"Coarse replay")
    d = load("thin258.json")["design"]
    budget = Budget(pilot["axis"])
    polys = series(data["rows"])
    out = []
    for j,(r,s,b,p) in enumerate(zip(data["rows"],scout["rows"][:-1],pilot["rows"][:-1],polys,strict=True)):
        need(r["input"]==digest(a[:,j].tobytes()) and
             s["input"]==b["input"]==digest(coarse[:,j].tobytes()),"Column key")
        record = (F(r["raw"],U),F(r["projected"],U))
        q = charge(record,d,pilot["rate"],1)
        passed = F(q["gamma"])<=GAMMA and q["joint"]<=CAP
        fresh = find(p,dict(input=r["input"],depth=27,**q),budget)
        cases = [refine(g,p,fresh["groups"]) for g in s["groups"]] if passed else []
        out.append(dict(index=j,coarse=s["input"],fine=r["input"],charge=q,passed=passed,
                        cases=cases,refit=fresh))
    flat = [c for r in out for c in r["cases"]]
    goals = []
    for i,h in enumerate(TARGETS):
        upgrade = [r["plans"][i]["upgrade"] for r in scout["rows"][:-1]]
        bought = sum(upgrade)
        plan = scout["summary"]["targets"][i]
        # For the pilot-only policies, use no fine data on skipped rows.
        counts = [sum(g["count"] for g in r["refit"]["groups"] if 1000*g["inner"]<=h)
                  if take else s["plans"][i]["now"] for r,s,take in
                  zip(out,scout["rows"][:-1],upgrade,strict=True)]
        stats = dict(h=h,forecasts=plan["later"],delivered=sum(c["realized"]<=h for c in flat),
                     useful=sum(c["realized"]<=h<c["was"] for c in flat),
                     conservative=sum(c["forecast"]>h and c["fine"] is not None
                                      and c["fine"]<=h for c in flat),
                     direct_map=sum(counts),requested=bought,
                     units=(24*len(out)+3*bought)*N,extra_units=3*bought*N,
                     total_bits=N*(packed["index_bits"]*len(out)+packed["residue_bits"]*bought),
                     saved_bits=N*packed["residue_bits"]*(len(out)-bought),
                     mask_bits=len(out),control_units=3*(len(out)-bought)*N)
        goals.append(stats)
    s = dict(targets=goals,gate=sum(r["passed"] for r in out),proxies=sum(bool(c["proxy"]) for c in flat),
             linked=sum(c["index"] is not None for c in flat),strict=sum(c["realized"]<=c["forecast"] for c in flat),
             cases=len(flat),refit={k:sum(r["refit"]["cost"][k] for r in out) for k in out[0]["refit"]["cost"]})
    print(s,flush=True)
    return dict(rows=out,summary=s,unit=T,radius=MICRO,position=NM)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("fine262.json",encoded(dict(inputs=src,**run())),write)

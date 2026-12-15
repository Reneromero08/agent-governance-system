"""Recount every proposed disk and enclose each matched reference root to one ten-billionth.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from itertools import combinations
from math import isqrt
from flint import ctx,acb,acb_poly,arb
import numpy as np

from grade260 import reference,census,Q,GUARD
from truth260 import path
from grade254 import load,check
from peel227 import need,save,lock,mode,encoded,digest

SRC = ("grade261.py","locate261.json","budget261.json","PLAN261.md",
       "grade260.py","truth260.py","truth260.json","frame257.py","grade254.py",
       "contour260.json","plot260.py","contour260.py","posterior260.json")
UNIT = 10**12
RADIUS = 100  # 10^-10, on the unit grid


def xy(t):
    return acb(arb(t[0])/UNIT-3,arb(t[1])/UNIT-7)


def validate_point(poly,center):
    # Newton only suggests a location. A fresh Taylor disk around the
    # rounded point has to prove the answer on the reference function.
    c = complex(center[0]/Q-3,center[1]/Q-7)
    a = np.array([complex(z) for z in poly.coeffs()])
    f = np.polynomial.polynomial.polyval
    b = a[1:]*np.arange(1,len(a))
    for _ in range(10):
        derivative = f(c,b)
        if abs(derivative)<1e-10:
            return None
        c -= f(c,a)/derivative
        if abs(c)>8:
            return None
    t = [round((c.real+3)*UNIT),round((c.imag+7)*UNIT)]
    v = poly(acb_poly([xy(t),1]))
    h = arb(RADIUS)/UNIT
    tail = arb(0)
    for r in reversed(v.coeffs()[2:]):
        tail = tail*h+abs(r)
    if h*abs(v[1])>abs(v[0])+tail*h**2+arb(1)/GUARD:
        return t
    return None


def distance_upper(z,center):
    return isqrt(sum((x-y*(UNIT//Q))**2 for x,y in zip(z,center,strict=True)))+1+RADIUS


def disjoint(centers):
    return all(sum((u-v)**2 for u,v in zip(p["center"],q["center"],strict=True))
               >(p["radius"]+q["radius"])**2 for p,q in combinations(centers,2))


def known(rows):
    # Only the grader opens the earlier single disks or illustrated
    # positions. The illustration used the same Newton seeds at index 55.
    from contour260 import series,proposals
    history = load("contour260.json")["rows"]
    small = series([load("posterior260.json")["rows"][55]])
    points,_ = proposals(small[0])
    ctx.prec = 224
    need(len(points)==6 and len(history)==76,"Earlier exposures")
    records = []
    for i,(t,r) in enumerate(zip(history,rows,strict=True)):
        need(t["input"]==r["input"],"Binding")
        controls = [t["disk"]]
        if i==55:
            controls += [dict(center=p,radius=200) for p in points]
        records.append(controls)
    return records


def compare(j,poly,other,row,history):
    full = census(poly)
    expected = row["total"]
    problems = []
    if full["count"]!=expected:
        problems.append("outer")
    cache = {}
    arms = {}
    for name in ("grid","moments"):
        record = row[name]
        cases = dict(record["arms"])
        if name=="grid":
            cases["fixed"] = record["fixed"]
        if record["groups"]:
            cases["groups"] = record["groups"]
        for kind,entries in cases.items():
            tag = name+"_"+kind
            if not disjoint(entries):
                problems.append(tag+" overlap")
            errors = []
            for i,t in enumerate(entries):
                key = tuple(t["center"])+(t["radius"],)
                if key not in cache:
                    cache[key] = census(poly,t)
                if cache[key]["count"]!=t["count"]:
                    errors.append(i)
            if errors:
                problems.append(tag+" wrong")
            arms[tag] = dict(tried=len(entries),errors=errors)
    targets = row["moments"]["arms"]["packed"]
    locations = []
    for i,t in enumerate(targets):
        x = validate_point(poly,t["center"])
        correct = x is not None and distance_upper(x,t["center"])<t["radius"]*(UNIT//Q)
        if not correct:
            problems.append("point "+str(i))
        dist = distance_upper(x,t["center"]) if correct else None
        familiar = correct and any(distance_upper(x,h["center"])<h["radius"]*(UNIT//Q)
                                   for h in history)
        # Half-size check is post-grade. It tests conservatism on this
        # table, not the conditional all-noise certificate.
        disk = dict(center=t["center"],radius=F(t["radius"],2))
        half = census(poly,disk)
        shift = census(other,t)
        locations.append(dict(reference=x,prior=familiar,upper=dist,
                              half=half["count"],cyclic=shift["count"],
                              half_pieces=half["leaves"],cyclic_pieces=shift["leaves"]))
    return dict(input=row["input"],rectangle=full,arms=arms,points=locations,
                mistakes=problems,circles=len(cache),pieces=sum(a["leaves"] for a in cache.values()))


def run():
    ctx.prec,ctx.threads = 224,1
    ref = load("truth260.json")
    data = load("locate261.json")
    check(data["inputs"])
    check(ref["inputs"])
    need(data["xy"]==Q and len(ref["rows"])==len(data["rows"])==76 and
         path().is_file() and not path().is_symlink() and digest(path().read_bytes())==ref["archive"],
         "Reference file and roster")
    histories = known(data["rows"])
    waves = reference(np.fromfile(path(),dtype="<f8").reshape(76,-1))
    out = []
    for i,(r,t,s,p) in enumerate(zip(data["rows"],ref["rows"],histories,waves,strict=True)):
        need(t["input"]==r["input"] and len(r["input"])==64,"Changed binding")
        result = compare(i,p,waves[(i+1)%76],r,s)
        out.append(dict(id=t["id"],**result))
        if i%8==7:
            print("graded",i+1,flush=True)
    points = [z for w in out for z in w["points"]]
    s = dict(problems=[i for i,w in enumerate(out) if w["mistakes"]],
             full=sum(w["rectangle"]["count"] for w in out),disks=len(points),
             unseen_locations=sum(not z["prior"] for z in points),half=sum(z["half"]==1 for z in points),
             shifted=sum(z["cyclic"]==1 for z in points),
             max_upper=max((z["upper"] or 0) for z in points),
             unique_disks=sum(w["circles"] for w in out),
             pieces=sum(w["pieces"] for w in out),
             arms={k:sum(w["arms"][k]["tried"] for w in out) for k in out[0]["arms"]})
    print(s,flush=True)
    return dict(rows=out,summary=s,reference_unit=UNIT,uncertainty=RADIUS)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("grade261.json",encoded(dict(inputs=src,**run())),write)

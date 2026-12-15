"""Grade the sealed group and every proposed disk in all three analytic worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh worlds261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import factorial
from flint import acb,acb_poly,arb,ctx

from double261 import system,ball,D,X,Y,Q as PRIME
from grade260 import ORDER,GUARD,Q,census
from grade261 import UNIT,RADIUS,disjoint,validate_point
from grade254 import check,load
from search261 import select
from peel227 import lock,need,digest,save,mode,encoded

SRC = ("worlds261.py","grade261.py","grade260.py","cluster261.json","double261.json",
       "double261.py","CLUSTERPLAN261.md","grade254.py","search261.py")


def series(c,f):
    # Translate straight to the grading origin. On the disk of radius 8
    # use the mass at sigma seven for an independent exponential tail.
    need(max(f.values())<arb(342)/100,"Frequency")
    mass = sum(abs(t)*(-lam*ball(7-X)).exp() for m,t in c.items() for lam in [f[m]])
    tail = mass*(12*arb(342)/100).exp()*arb(28)**(ORDER+1)/factorial(ORDER+1)
    need(mass<2 and tail<arb(1)/GUARD,"Reference tail")
    a = {m:t*(-f[m]*acb(ball(3-X),ball(7-Y))).exp() for m,t in c.items()}
    out = [sum(a.values())]
    for j in range(1,ORDER+1):
        a = {m:-t*f[m]/j for m,t in a.items()}
        out.append(sum(a.values()))
    return acb_poly(out)


def compare(k,poly,u,row,extension):
    outer = census(poly)
    need(outer["count"]==row["total"],"Census mismatch")
    cache = {}
    def tally(d):
        key = tuple(d["center"])+(d["radius"],)
        if key not in cache:
            cache[key] = census(poly,d)
        need(cache[key]["count"]==d["count"],"Wrong disk")
        return cache[key]
    counts = {}
    for name in ("grid","moments"):
        t = row[name]
        arms = dict(t["arms"])
        if name=="grid":
            arms["fixed"] = t["fixed"]
        for rule,disks in arms.items():
            need(disjoint(disks),"Control overlap")
            counts[name+"_"+rule] = sum(tally(d)["count"] for d in disks)
    groups = row["moments"]["groups"]+extension
    disks = row["moments"]["arms"]["packed"]+groups
    need(disjoint(disks) and select(disks*2)==select(disks),"Duplicates")
    need(sum(tally(d)["count"] for d in disks)==outer["count"],"Unaccounted")
    fixed = tally(dict(center=[int(X*Q),int(Y*Q)],radius=20000,count=2))
    positions = [[int(X*UNIT),int(Y*UNIT)]]*2
    if k:
        offsets = [u,-u] if k==1 else [1j*u,-1j*u]
        positions = [validate_point(poly,[round(Q*(float(X)+t.real)),
                                          round(Q*(float(Y)+t.imag))]) for t in offsets]
        need(all(positions) and positions[0]!=positions[1],"Unresolved reference")
        need(all((x-int(X*UNIT))**2+(y-int(Y*UNIT))**2<(UNIT//100-RADIUS)**2
                 for x,y in positions),"Location")
    cover = [d for d in groups if d["count"]==2 and d["radius"]>6240 and
             (d["center"][0]-int(X*Q))**2+(d["center"][1]-int(Y*Q))**2<(d["radius"]-6240)**2]
    need(len(cover)==1,"Group must include both displaced roots")
    return dict(sign=k,outer=outer,controls=counts,fixed=fixed,disks=len(cache),
                arcs=sum(t["leaves"] for t in cache.values()),group=tally(cover[0]),
                reference=positions)


def run():
    data,answers = load("double261.json"),load("cluster261.json")
    for r in (data,answers):
        check(r["inputs"])
    need(answers["input"]==data["packet"]["sha256"] and answers["restored"],"Binding")
    row,second = answers["first"],answers["second"]
    need(row["input"]==answers["input"] and second["left"]==0,"Incomplete")
    c,f,v,x,det = system()
    ctx.prec = 288
    leading = sum(t*f[m]**2 for m,t in c.items())/2
    u = complex((-ball(D)*v/leading).sqrt())
    tests = []
    for k in (0,1,-1):
        wave = {**c,PRIME:c[PRIME]+k*ball(D)*v}
        tests.append(compare(k,series(wave,f),u,row,second["extended"]))
    cross = min((x-a)**2+(y-b)**2 for x,y in tests[1]["reference"]
                for a,b in tests[2]["reference"])
    need(cross>(int(F(784,100000)*UNIT)+2*RADIUS)**2,"Split separation")
    s = dict(count=row["total"],corner=row["outer"]["coarse"],
             singles=len(row["moments"]["arms"]["packed"]),first_left=row["moments"]["unlocated"],
             group=second["extended"],left=second["left"],arcs=sum(t["arcs"] for t in tests),
             circles=sum(t["disks"] for t in tests),duplicates_rejected=True,
             forecasts=row["moments"]["unlocated"]==2 and len(second["extended"])==1)
    print("Common-tape grades",s,flush=True)
    return dict(summary=s,worlds=tests,unit=UNIT,root_error=RADIUS)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("worlds261.json",encoded(dict(inputs=src,**run())),write)

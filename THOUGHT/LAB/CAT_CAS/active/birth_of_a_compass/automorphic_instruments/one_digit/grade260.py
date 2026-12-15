"""Grade all contours by enclosed complex argument increments on the archived coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from math import factorial
from collections import Counter
import numpy as np
from flint import arb,acb,arb_mat,acb_mat,acb_poly,ctx
from frame257 import ball
from grade254 import load,check
from truth260 import path,exact
from peel227 import need,digest,save,mode,encoded,lock

SOURCES = ("grade260.py","truth260.json","truth260.py","local260.json",
           "tight260.json","contour260.json","posterior260.json",
           "grade254.py","frame257.py","PLAN260.md")
ORDER = 184
GUARD = 10**30
Q = 10**6
LEFT,RIGHT,BOTTOM,TOP = F(1,2),F(6),F(87,200),F(2523,200)
BOX = [(LEFT,BOTTOM),(RIGHT,BOTTOM),(RIGHT,TOP),(LEFT,TOP)]
SCALE = 10**12


def reference(data):
    # Independently enumerate the Gaussian frequencies in the open sector.
    ns = sorted({a*a+b*b for a in range(2,69) for b in range(1,a)
                 if 5<a*a+b*b<=68*68})
    need(len(ns)==data.shape[1]==1267,"Sector")
    # Taylor series about 3+7i, on the full radius-eight disk.
    L = arb(342)/100
    need((arb(max(ns))/5).log()/2<L and 8*L<28 and
         max((x-3)**2+(y-7)**2 for x,y in BOX)<64,"Region")
    tail = (12*L).exp()*arb(28)**(ORDER+1)/factorial(ORDER+1)
    need(tail<arb(1)/GUARD,"Series remainder")
    cols = []
    for m in ns:
        w = (arb(5)/m).log()/2
        c = [(acb(-4,7)*w).exp()]
        for k in range(1,ORDER+1):
            c.append(c[-1]*w/k)
        cols.append(c)
    weights = [exact(row) for row in data]
    need(max(sum(map(abs,row)) for row in weights)<1,"Mass")
    a = arb_mat([[ball(q) for q in row] for row in weights])
    polys = (a*acb_mat(cols)).tolist()
    for t in polys:
        t[0] += 1
    return [acb_poly(c) for c in polys]


def census(poly,disk=None):
    # On each accepted arc the entire function stays inside a disk
    # excluding zero. Both argument increments are in (-pi,pi).
    eps = arb(1)/GUARD
    tiny = arb(0,eps)
    fuzz = acb(tiny,tiny)
    total,reverse = arb(0),arb(0)
    depth,leaves,panels,attempts = 0,0,0,0
    reserve = None
    def panel(center,r,start,end,at,length):
        nonlocal panels
        panels += 1
        q = poly(acb_poly([center,1]))
        deriv = arb(0)
        for c in reversed(q.derivative().coeffs()):
            deriv = abs(c)+r*deriv
        def walk(a,b,span,k):
            nonlocal total,reverse,depth,leaves,attempts,reserve
            attempts += 1
            depth = max(k,depth)
            mid = (a+b)/2
            gap = abs(q(at(mid)))-deriv*span/2-eps
            if gap>0:
                z0,z1 = q(at(a))+fuzz,q(at(b))+fuzz
                up,down = (z1/z0).arg(),(z0/z1).arg()
                if abs(up)<arb.pi() and abs(down)<arb.pi():
                    total += up
                    reverse += down
                    leaves += 1
                    low = int((gap*SCALE).lower().floor().unique_fmpz())
                    reserve = low if reserve is None else min(reserve,low)
                    return
            need(k<24,"Grade unresolved")
            walk(a,mid,span/2,k+1)
            walk(mid,b,span/2,k+1)
        walk(start,end,length,0)
    if disk is None:
        for a,b in zip(BOX,BOX[1:]+BOX[:1],strict=True):
            x,y = a
            dx,dy = (b[0]-x)/12,(b[1]-y)/12
            step = acb(ball(dx),ball(dy))
            for j in range(12):
                o = acb(ball(x-3),ball(y-7))+(2*j+1)*step/2
                panel(o,abs(step)/2,F(-1,2),F(1,2),
                      lambda t:step*ball(t),abs(step))
    else:
        u,v = (F(k,Q) for k in disk["center"])
        r = F(disk["radius"],Q)
        need(0<r<=min(u-LEFT,RIGHT-u,v-BOTTOM,TOP-v),"Escaped disk")
        panel(acb(ball(u-3),ball(v-7)),ball(r),F(0),F(1),
              lambda t:ball(r)*acb(0,2*arb.pi()*ball(t)).exp(),2*arb.pi()*ball(r))
    n = (total/(2*arb.pi())).unique_fmpz()
    m = (reverse/(2*arb.pi())).unique_fmpz()
    need(n is not None and n>=0 and m is not None and m==-n,"Argument")
    return dict(count=int(n),reverse=int(m),depth=depth,leaves=leaves,
                margin=reserve,panels=panels,attempts=attempts)


def run():
    ctx.prec,ctx.threads = 224,1
    truth,a,b,c = map(load,("truth260.json","contour260.json","tight260.json","local260.json"))
    for item in (truth,a,b,c):
        check(item["inputs"])
    need(path().is_file() and not path().is_symlink() and
         digest(path().read_bytes())==truth["archive"],"Rebuild with truth260.py --check")
    data = np.fromfile(path(),dtype="<f8").reshape(76,-1)
    polys = reference(data)
    need(a["grid"]==Q and a["box"]==[str(t) for t in (LEFT,RIGHT,BOTTOM,TOP)] and
         a["unit"]==b["unit"]==c["unit"]==truth["scale"]==SCALE,"Dimensions")
    local = {r["index"]:r for r in c["rows"]}
    out = []
    for j,(p,t,u,v) in enumerate(zip(polys,truth["rows"],a["rows"],b["rows"],strict=True)):
        need(t["input"]==u["input"]==v["input"]==local.get(j,u)["input"],"Key")
        box = census(p)
        disk = u["disk"]
        circle = census(p,disk) if disk["count"] is not None else None
        counts = [w["rectangle"]["count"] for w in (u,v,local.get(j,v))]
        out.append(dict(id=t["id"],input=t["input"],rectangle=box,disk=circle,
                        estimates=counts,one=disk["count"],naive=u["rectangle"]["coarse"],
                        shifted=disk.get("shifted_veto"),covered=t["halfplane"]<=v["radius"]))
        if j%16==15:
            print("graded",j+1,flush=True)
    def score(predicted,actual):
        pairs = [(j,x,y) for j,(x,y) in enumerate(zip(predicted,actual,strict=True)) if x is not None]
        return dict(released=len(pairs),errors=[j for j,x,y in pairs if x!=y])
    target = [q["rectangle"]["count"] for q in out]
    disks = score([q["one"] for q in out],[q["disk"]["count"] if q["disk"] else None for q in out])
    results = [score([q["estimates"][j] for q in out],target) for j in range(3)]
    corner = score([q["naive"] for q in out],target)
    cyclic = score([q["estimates"][-1] for q in out],target[1:]+target[:1])
    veto = sum(bool(q["shifted"]) for q in out)
    total = sum(target)
    verdict = (results[0]["released"]>=60 and not results[0]["errors"]
               and disks["released"]>=50 and not disks["errors"])
    print("Rectangles",results,"disks",disks,"zeros",total,"distribution",dict(Counter(target)))
    print("Vetoes",veto,"wrong after shift",len(cyclic["errors"]),"wrong corners",len(corner["errors"]))
    return dict(rows=out,box=results,disk=disks,coarse=corner,cyclic=cyclic,
                veto=veto,zeros=total,first_passed=verdict,scale=SCALE,order=ORDER)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCES}
    save("grade260.json",encoded(dict(inputs=src,**run())),write)

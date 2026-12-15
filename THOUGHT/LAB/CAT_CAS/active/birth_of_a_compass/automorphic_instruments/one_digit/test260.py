"""Verify one shared integer tape, all costs, contour controls and the Gram formula.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from flint import arb,acb,ctx
import numpy as np
from frame257 import ball
from thin258 import H,COORD
from grade254 import load,check
from boundary260 import coefficients_at_origin,P,Q,X,Y,run as obstruction
from posterior260 import E,PRICE,nearest
from observer258 import SCALE
from contour260 import turn,distance
from tight260 import product
from peel227 import need,save,digest,encoded,mode,lock

SRC = ("test260.py","boundary260.py","boundary260.json","contour260.py","contour260.json",
       "posterior260.py","posterior260.json","tight260.py","tight260.json","local260.json",
       "truth260.json","robust260.json","grade260.json","grade254.py","frame257.py",
       "observer258.py","thin258.py","thin258.json","stimulus260.json")


def collision():
    # Independently solve via two complex quotients, not Cramer's
    # rule. On the actual grid verify one common *integer* reply.
    a,b = coefficients_at_origin()
    f = {m:-(arb(m)/5).log()/2 for m in a|b}
    z = acb(ball(X),ball(Y))
    w = {m:ball(v)*(f[m]*z).exp() for m,v in (a|b).items()}
    def read(v):
        u,t = v/w[P],w[Q]/w[P]
        y = u.imag/t.imag
        return u.real-y*t.real,y
    x,y = read(-sum(w[m] for m in a))
    d = sum(f[m]*w[m] for m in a)+f[P]*w[P]*x+f[Q]*w[Q]*y
    u,v = read(d)
    def enclose(q):
        return [int((q*PRICE).lower().floor().unique_fmpz()),
                int((q*PRICE).upper().ceil().unique_fmpz())]
    ref = load("boundary260.json")["stats"]
    need(all(enclose(h)==ref[k] for k,h in zip("xyuv",(x,y,u,v),strict=True)),"Coordinates")
    ticks = []
    largest = 0
    e = ball(E)
    for j in range(10240):
        s = acb(7,ball(j*H))
        terms = {m:ball(v)*(s*f[m]).exp() for m,v in (a|b).items()}
        g = sum(terms[m] for m in a)+terms[P]*x+terms[Q]*y
        delta = e*(terms[P]*u+terms[Q]*v)
        tick = nearest(abs(g).log()*SCALE)
        ticks.append(tick+SCALE)
        for other in (g+delta,g-delta):
            r = abs(abs(other).log()-arb(tick)/SCALE)
            need(r<e,"Separated at sensor")
            largest = max(largest,int((r*10**24).upper().ceil().unique_fmpz()))
    need(max(map(abs,ticks))<4*SCALE,"Common log gain")
    return dict(sites=len(ticks),integer_sha=digest(np.array(ticks,dtype="<i8").tobytes()),
                log_ticks=largest,unit=10**24)


def transform(n,a,b,y):
    # The frozen T(0) shortcut only handled a=b. Distinct frequencies
    # never call that branch. Include the middle ramp in general.
    if y is not None or a==b:
        return product(n,a,b,y)
    a,b = sorted((a,b))
    flat = a*b*(2*n-2*b+1)
    ramp = a*(b-a)*(b+a-1)
    edge = a*(a-1)*(2*a-1)//3
    return (flat+ramp+edge)/arb(a*b*(2*n-a)*(2*n-b))


def gram():
    need(product(2,1,2)==arb(1)/4 and
         (transform(2,1,2,None)-arb(1)/3).contains(0),"Lost unused-branch failure")
    # Small exact-shape checks include coinciding corners at zero.
    small = 0
    for n in range(1,10):
        for a in range(1,n+1):
            for b in range(1,n+1):
                for y in (None,arb(3)/7):
                    value = sum(min(a,n-abs(j))*min(b,n-abs(j))*
                                ((j*y).cos() if y is not None else arb(1))
                                for j in range(1-n,n))/(a*b*(2*n-a)*(2*n-b))
                    actual = transform(n,a,b,y)
                    need((actual-value).contains(0),"Small trapezoid")
                    if y is not None or a==b:
                        need((product(n,a,b,y)-value).contains(0),"Used branch")
                    small += 1
    # Floating diagnostic against direct sampled inner products.
    # All mathematical upper bounds still use interval arithmetic.
    plan = load("thin258.json")["design"]
    n = plan["sites"]
    h = [min(e,2*n-e) for e in plan["L"]]
    t = np.arange(n)
    phase = [(arb(m)/5).log()*ball(H)/2 for m in COORD]
    rows = np.array([np.minimum(l,n-t)*np.cos(float(x)*t)/(l*(2*n-l))
                     for x,l in zip(phase,h,strict=True)])
    direct = 2*(rows@rows.T)-np.outer(rows[:,0],rows[:,0])
    checked = 0
    for i,a in enumerate(h):
        for j in range(i+1):
            b = h[j]
            x,y = phase[i],phase[j]
            need(x+y>0 and (i==j or x-y>0),"Diagonal dispatch")
            g = (transform(n,a,b,x-y if i!=j else None)+transform(n,a,b,x+y))/2
            need(abs(float(g)-direct[i,j])<1e-14,"Full trapezoid")
            checked += 1
    return dict(toy=small,full=checked,absolute_tolerance="1e-14")


def alias():
    # 1 + exp(-(s-7)*log(2)/2)/8 on Re(s)=1/2. Radius 2^(1/4).
    # A full period returns to the same point. Four quarter turns
    # give a clockwise polygon, proved by 2^(1/4)>1.
    a = nearest(arb(2)**(arb(1)/4)*PRICE)
    need(a>PRICE+1,"Interior")
    pts = [(PRICE+a,0),(PRICE,-a),(PRICE-a,0),(PRICE,a)]
    def winding(q):
        return sum(turn(u,v) for u,v in zip(q,q[1:]+q[:1],strict=True))
    need(winding(pts)==-1 and winding(pts[::-1])==1 and winding(pts[:1])==0,
         "Ray convention")
    need(distance((1,1),(-1,-1))==0 and distance((2,4),(2,4))==4 and
         distance((-4,3),(4,3))==3,"Chord")
    return dict(endpoint=0,clockwise=-1,reversed=1)


def inspect():
    initial,tight,late,truth,grade,wide = [load(k+"260.json") for k in
        ("contour","tight","local","truth","grade","robust")]
    need(grade["first_passed"] and not grade["disk"]["errors"] and
         all(not r["errors"] for r in grade["box"]),"Grading")
    need(len(grade["rows"])==len({t["input"] for t in grade["rows"]})==76 and
         sorted(t["id"] for t in grade["rows"])==list(range(76)),"Roster")
    for a,b,r,t,u in zip(initial["rows"],tight["rows"],grade["rows"],truth["rows"],
                         wide["rows"],strict=True):
        need(r["input"]==a["input"]==b["input"]==u["input"]==t["input"],"Key")
        c = r["rectangle"]["count"]
        need(c==-r["rectangle"]["reverse"] and r["disk"]["count"]==1 and
             r["disk"]["reverse"]==-1 and r["shifted"] and r["covered"],"Counts")
        need(u["member"] and u["same_disk"] and u["disk"]["count"]==1 and
             (u["local"] or u["rectangle"])["count"]==c,"Retrospective fit")
        need(t["free"]==t["fixed"]=="out" and t["product_misses"]==647,
             "Lost nominal failure")
    need(len(late["rows"])==1 and late["rows"][0]["index"]==55,"Retries")
    def total(rows,k,measure):
        return sum((r.get(k) or {}).get(measure,0) for r in rows)
    def costs(group):
        rows = group["rows"]
        return dict(vertices=total(rows,"rectangle","vertices")+total(rows,"local","vertices"),
                    proposals=total(rows,"disk","proposals"),pairs=total(rows,"disk","newton_pairs"),
                    tries=total(rows,"disk","tried"))
    return dict(released=[x["released"] for x in grade["box"]],
                disks=grade["disk"]["released"],zeros=grade["zeros"],
                shifted_wrong=len(grade["cyclic"]["errors"]),corners_wrong=len(grade["coarse"]["errors"]),
                costs=list(map(costs,(initial,tight,late,wide))),
                grade_pieces=[total(grade["rows"],k,"leaves") for k in ("rectangle","disk")])


def run():
    for f in SRC:
        if f.endswith(".json"):
            check(load(f).get("inputs",{}))
    ctx.prec,ctx.threads = 192,1
    s = inspect()
    out = load("boundary260.json")
    out.pop("inputs")
    need(out==obstruction(),"Analytic family")
    concrete = collision()
    print(s,concrete,flush=True)
    return dict(summary=s,witness=concrete,gram=gram(),alias=alias())


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("test260.json",encoded(dict(inputs=src,**run())),write)

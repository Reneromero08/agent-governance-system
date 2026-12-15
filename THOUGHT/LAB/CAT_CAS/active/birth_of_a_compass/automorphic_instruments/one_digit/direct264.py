"""Enclose both complex roots from the hidden waves and recheck each received tick.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh direct264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import isqrt
from fractions import Fraction as F
from flint import acb,arb
from sites262 import Frame
from double261 import E,X,Y,SCALE,ball
from grade261 import UNIT,validate_point,RADIUS,Q
from grade254 import load,check
from coherent262 import distance
from worlds261 import series
from off264 import SEEDS,GAINS,control
from prices264 import TARGET
from peel227 import lock,digest,need,save,mode,encoded

SRC = ("direct264.py","DELIVERY264.md","off264.py","off264.json","pick264.py","pick264.json",
       "prices264.py","angle264.json","grade261.py","worlds261.py","grade254.py","sites262.py",
       "double261.py","coherent262.py","peel227.py")


def independent(f,seed,gain,ids,ticks):
    v,_ = control(f,seed)
    d = {p:a*f.u[p] for p,a in v.items()}
    w = {m:y+d.get(m,0) for m,y in f.a.items()}
    # Reconstruct directly from the actual coefficients at z0,
    # including the translated gain. No dependence on the fit.
    from double261 import H
    for j,k in zip(ids,ticks,strict=True):
        z = acb(ball(7-X),ball(j*H-Y))
        t = sum(a*(-f.f[m]*z).exp() for m,a in w.items())
        need(abs(abs(t).log()+ball(gain)-arb(k)/SCALE)<ball(E),"Reading")
    poly = series(w,f.f)
    seed0 = complex((-sum(d.values())/f.a2).sqrt())
    roots = [validate_point(poly,[round(Q*(float(X)+t.real)),round(Q*(float(Y)+t.imag))])
             for t in (seed0,-seed0)]
    base = [int(UNIT*X),int(UNIT*Y)]
    need(all(roots) and distance(*roots)>2*RADIUS and
         all(distance(v,base)+1+RADIUS<UNIT//5 for v in roots),"Pair")
    return roots,[i+j-2*a for i,j,a in zip(*roots,base,strict=True)]


def run():
    target = load("pick264.json")
    control = load("off264.json")
    for d in (target,control):
        check(d["inputs"])
    ids = load("angle264.json")["selected"]["ids"]
    f = Frame()
    cases = [(SEEDS[0],GAINS[0]),(SEEDS[0],GAINS[0]+F(1,2)),(SEEDS[1],GAINS[1])]
    scores = []
    for (seed,gain),x,y in zip(cases,control["packets"],target["rows"],strict=True):
        need(digest(encoded(x))==y["key"] and target["unit"]==UNIT,"Identity")
        refs,total = independent(f,seed,gain,ids,x)
        s = dict(seed=seed,gain=str(gain),roots=refs,ok=y["ok"],pass_target=False)
        if y["ok"]:
            a,b = [int(y["code"][j:j+40],2)-2**39 for j in (1,41)]
            need([a,b]==y["offset"] and y["code"][0]=="1","Point code")
            e = isqrt((total[0]-2*a)**2+(total[1]-2*b)**2)//2+1+RADIUS
            s.update(error=e,price=y["bound"],pass_target=e<=y["bound"]<TARGET)
        scores.append(s)
    a,b,_ = target["rows"]
    same = a["ok"] and b["ok"] and all(a[k]==b[k] for k in ("code","proposal","error"))
    summary = dict(returned=sum(t["ok"] for t in scores),same=same,
                   correct=sum(t["pass_target"] for t in scores),
                   errors=[t.get("error") for t in scores],measurements=3*len(ids),
                   distinct=2*len(ids),readings_bits=target["bits"]*3,
                   replies_bits=3*target["output"],depth_units=3*target["depth"])
    print("Sparse decision",summary,flush=True)
    return dict(scores=scores,summary=summary,unit=UNIT)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("direct264.json",encoded(dict(inputs=src,**run())),write)

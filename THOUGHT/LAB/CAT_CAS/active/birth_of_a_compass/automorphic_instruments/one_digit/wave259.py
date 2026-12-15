"""Return separate decisions on a complex value, its phase and pointwise exclusion of zero.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from functools import lru_cache
from flint import arb,acb,ctx
from grade254 import load
from frame257 import ball
from observer258 import plan,NS
from observer259 import base
from tube259 import TICKS
from peel227 import save,mode,need,lock,digest,encoded

SOURCE = ("wave259.py","joint259.json","jointcheck259.json","observer259.py",
          "observer258.py","thin258.json","phase259.json","tube259.py","frame257.py",
          "compare259.py","phase259.py","audit257.py")


@lru_cache(maxsize=1)
def public():
    a = load("joint259.json")
    need(a["passed"] and a["depth"]==27,"Bound")
    return [(F(s),F(r["joint"],a["unit"])) for s,r in a["rows"].items()]


def decide(sigma,x,y):
    # x and y are component forecasts rounded to 1e-12. A monotone
    # envelope valid at any smaller sigma also covers this prediction.
    radii = [r for s,r in public() if s<=sigma]
    if not radii:
        return dict(status="outside",value=None,phase=None)
    e = min(radii)+F(1,TICKS)
    m2 = F(x*x+y*y,TICKS**2)
    sine = F(3,100)-F(3,100)**3/6
    return dict(status="eligible",radius=str(e),value=e<=F(3,100),
                phase=m2*sine**2>e*e,excludes_zero=m2>e*e)


def predict(points,b,acquire):
    # Conditional on the same exact-clock model as the base solve. The
    # inverse iteration is floating point. The point sum encloses its
    # exported coefficients and checks rounding to the output grid.
    ctx.prec,ctx.threads = 160,1
    keys = [(F(s),F(t)) for s,t in points]
    need(type(b) is int and 0<=b<=34,"Depth")
    if b<27 or not any(s>=F(1,2) for s,_ in keys):
        return dict(sites=0,precision_units=0,status="outside",forecasts=[])
    bank = plan(load("thin258.json")["design"])
    packet = acquire(10240,b)
    need(packet.shape==(10240,1),"One log packet")
    coeff = base(bank,packet)[0][:,0]
    vector = [(ball(F(m,5)).log()/2,ball(F(float(c)))) for m,c in zip(NS,coeff,strict=True)]
    result = []
    for s,t in keys:
        if s<F(1,2):
            result.append(dict(status="outside"))
            continue
        z = acb(7-ball(s),-ball(t))
        y = 1+sum(c*(u*z).exp() for u,c in vector)
        ticks = [(a*TICKS+arb(1)/2).floor().unique_fmpz() for a in (y.real,y.imag)]
        if any(v is None for v in ticks):
            result.append(dict(status="numerical_uncertainty"))
            continue
        r,i = map(int,ticks)
        rec = decide(s,r,i)
        rec["components"] = [r,i] if rec["value"] else None
        result.append(rec)
    return dict(sites=10240,precision_units=b*10240,status="model_bound",
                ticks=TICKS,forecasts=result)


def run():
    def never(n,b):
        raise ValueError("Read outside scope")
    need(not predict([(1,0)],26,never)["sites"] and
         not predict([(0,0)],27,never)["sites"],"Early refusal")
    # Run the new interface on one of the already frozen inputs. Only raw
    # logs pass into predict. Rebuild the reference after its return.
    def acquire(n,b):
        from phase259 import generate
        return generate(n)[:,0:1].copy()
    from tube259 import SIGMAS,TIMES
    pts = [(s,t) for s in SIGMAS for t in TIMES]
    trial = predict(pts,27,acquire)
    old = load("phase259.json")
    from compare259 import inputs,exact
    truth = inputs()
    drift = {}
    errors = {}
    two_ticks = 0
    out = {}
    need(old["ticks"]==TICKS,"Grid")
    for k,g in old["answers"].items():
        for s,t,i,x,y,_,_ in g["records"]:
            rec = decide(F(s),x,y)
            row = out.setdefault(s,[0,0,0])
            row[0] += int(rec["value"])
            row[1] += int(rec["phase"])
            row[2] += int(rec["excludes_zero"])
            if k=="0" and i==0:
                a = trial["forecasts"][pts.index((F(s),F(t)))]
                need(a["phase"]==rec["phase"] and a["value"],"Single-column decision")
                u,v = a["components"]
                delta = max(abs(u-x),abs(v-y))
                drift[s] = max(delta,drift.get(s,0))
                two_ticks += int(delta>2)
                # Compare both implementations to the fixed analytic radius.
                # A two-tick equality check between different FP sums failed.
                ref = exact(truth,F(s),F(t))[0]
                for p,q in ((u,v),(x,y)):
                    val = acb(p,q)/TICKS
                    err = abs(val-ref)
                    need(err<ball(F(a["radius"])) and (not a["phase"] or
                         abs((val*ref.conjugate()).arg())<arb(3)/100),"Direct reference")
                    score = int((TICKS*err).upper().ceil().unique_fmpz())
                    errors[s] = max(score,errors.get(s,0))
    for s,v in load("jointcheck259.json")["retrospective"].items():
        need(out[s][:2]==[v["values"],v["angles"]],"Decision")
    print("value, phase, nonzero",out)
    print("Over two ticks",two_ticks,"drift",drift,"reference",errors)
    return dict(lookback=out,packet=trial["sites"],replayed=len(pts),ticks=TICKS,
                two_tick_failures=two_ticks,drift=drift,worst_complex=errors)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("wave259.json",encoded(dict(inputs=src,**run())),write)

"""Independent theta integral on the critical line, with a scalar falsifier.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
import json
from math import acos, cos, log, pi, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma

ROOT = Path(__file__).resolve().parent


def value(form, normalization, t, limit):
    # Two dimensions: the dual of a determinant-one lattice is a rotation.
    # Count the lattice directly without loading forecasts, CatOS or shell data.
    a,b,c = form
    volume = sqrt(a*c - b*b/4)
    shells = Counter(a*x*x+b*x*y+c*y*y
                      for x in range(-limit,limit+1) for y in range(-limit,limit+1)
                      if x or y)
    freqs = (pi / volume) * np.array(list(shells))
    counts = np.array(list(shells.values()))
    def f(v):
        return 2*cos(t*log(v))*float(np.exp(-v*freqs) @ counts)/sqrt(v)
    integral, estimate = quad(f,1,np.inf,epsabs=2e-13,epsrel=2e-13,limit=200)
    s = complex(.5,t)
    return (integral - 1/(.25+t*t))*(pi/volume)**s/gamma(s)/normalization, estimate


def run():
    out = []
    # The two smaller lattices have 4 and 6 units, respectively.
    for base,units,k,trace in [((1,0,1),4,4,1),((1,1,1),6,3,0)] + [
        ((1,1,c),2,4*c-1,2 if c==2 else 0) for c in (2,4,6,8)]:
        t0 = acos(trace/(2*sqrt(2)))/log(2)
        rows = []
        for t in (0.,1.,3.,t0):
            stability, errors = [], []
            def compute(form,norm):
                v,err = value(form,norm,t,22)
                w,_ = value(form,norm,t,16)
                stability.append(abs(v-w))
                errors.append(err)
                return v
            d = compute(base,units)
            g = compute((1,0,k),2)
            u = 2**(-complex(.5,t))
            scalar = (1-trace*u+2*u*u)*d
            expected = scalar
            if k >= 7:
                h = compute((2,1,base[2]//2),2)
                expected = (1+2*u*u)*d-2*u*h
            if max(abs(g-expected),max(stability)) >= 1e-10:
                raise ArithmeticError((base,t,g,expected,stability))
            if t==t0 and (abs(d)<1e-6 or ((abs(g)<1e-10) != (k<=7))):
                raise ArithmeticError(("zero test",base,t,g,d))
            rows.append(dict(t=round(t,12),abs_base=round(abs(d),12),
                abs_rectangle=round(abs(g),12),scalar_error=round(abs(g-scalar),12),
                identity_error=float(f"{abs(g-expected):.3g}"),
                quadrature_estimate=float(f"{max(errors):.3g}"),
                repeat_difference=float(f"{max(stability):.3g}")))
        out.append(dict(rectangle=k,scalar_trace=trace,checks=rows))
    return out


if __name__ == "__main__":
    results = run()
    path = ROOT/"phase.json"
    if sys.argv[1:]==["--check"]:
        old = json.loads(path.read_text())
        for r,a in zip(results,old,strict=True):
            if (r["rectangle"],r["scalar_trace"]) != (a["rectangle"],a["scalar_trace"]):
                raise ValueError("case drift")
            for x,y in zip(r["checks"],a["checks"],strict=True):
                if x.keys()!=y.keys() or any(abs(x[k]-y[k])>1e-10 for k in y):
                    raise ValueError((x,y))
    elif sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(results,indent=2)+"\n")
    else:
        raise SystemExit("use --check or --record")
    print("k, max error, |base| and |rectangle| at predicted scalar zero")
    for a in results:
        last = a["checks"][-1]
        print(a["rectangle"],max(x["identity_error"] for x in a["checks"]),
              last["abs_base"],last["abs_rectangle"])

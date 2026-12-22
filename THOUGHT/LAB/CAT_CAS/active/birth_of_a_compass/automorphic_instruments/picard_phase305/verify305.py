"""Study 305. Grade after committing the low-order forecast. Keep control misses.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
from pathlib import Path
import sys
import json
from hashlib import sha256
from math import sqrt, lcm
import numpy as np

EPS = 1e-5
TOL = 1e-6


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def record(stage):
    table = json.loads(Path(stage+"305.json").read_bytes())
    for p,h in table["inputs"].items():
        check(digest(Path("..")/p)==h,p)
    return table


def shell(table,i,j,e):
    meta = table["grids"][j][(e-1)%2]
    row = table["rows"][i][j]["readings"][(e-1)%2]
    check(meta["norm"] == row["norm"] == 13**e,"key")
    ordered = []
    for k in range(e//2+1):
        z = (3+2j)**(e-k)*(3-2j)**k
        ordered.append(sorted([abs(int(z.real)),abs(int(z.imag))],reverse=True))
    check(sorted(ordered)==sorted(meta["modes"]),"missing orbit")
    return np.array([row["coeff"][meta["modes"].index(p)] for p in ordered])


def moments(y):
    # Invert U_0 to U_4 for the one-coordinate marginal.
    a,b,c,d = [x[0] for x in y]
    return np.array([1.,a,b+1,c+2*a,d+3*b+2])


def null_poly(y):
    m = moments(y)
    H = m[np.add.outer(np.arange(3),np.arange(3))]
    err = []
    poly = []
    for d in (1,2):
        v = np.linalg.lstsq(H[:d,:d],-H[:d,d],rcond=None)[0]
        q = np.r_[v,1.]
        err.append(float(q @ H[:d+1,:d+1] @ q))
        poly.append(q.tolist())
    degree = next((k+1 for k,x in enumerate(err) if abs(x)<=TOL),None)
    roots = np.roots(poly[1][::-1])
    return dict(degree=degree,polynomials=poly,residual=err,
                roots=sorted(roots.real.tolist()) if np.isreal(roots).all() else None)


def certificate(y,mu,gap):
    # Bound distance to the fixed pair selected by the low grid, allowing
    # each raw orbit to move by EPS. No exact prior mean is needed.
    a, = y[0]
    b,t = y[1]
    u,h,q = y[3]
    d2 = (b+1-t)/2
    d4 = (2*u-8*h+6*q+18*b-16*t+10)/16
    line = 2*(b+1+t)-8*mu*a+4*mu**2
    spread = d4-2*gap**2*d2+gap**4
    upper_line = line+(4+8*abs(mu))*EPS
    upper_spread = spread+(50/16+2*gap**2)*EPS
    check(upper_line>=0 and upper_spread>=0,"incompatible error budget")
    mse = upper_line/2+2*min(sqrt(upper_spread),upper_spread/gap**2)
    return dict(line=line,spread=spread,d2=d2,d4=d4,rms=sqrt(mse),
                radius_line=upper_line-line,radius_spread=upper_spread-spread)


def comparison(y,f,name):
    if not f["valid"]:
        return [None,None]
    return [float(np.max(abs(y[e-1]-f[str(e)][name]))) for e in (3,4)]


def score(i,forecasts,low,high):
    f = forecasts[i]
    readings = [[shell(low if e<3 else high,i,j,e) for e in range(1,5)] for j in (0,1)]
    delta = float(np.max(abs(np.concatenate(readings[0])-np.concatenate(readings[1]))))
    if not f["valid"]:
        return dict(index=i,passed=False,invalid=True,delta=delta)
    entries = []
    for y in readings:
        null = null_poly(y)
        cert = certificate(y,f["mu"],f["gap"])
        direct = comparison(y,f,"minimal")
        other = comparison(y,f,"rival")
        shift = comparison(y,forecasts[(i+1)%18],"minimal")
        simple = max(abs(y[e-1][0]-f[str(e)]["marginal"]) for e in [3,4])
        root_error = max(abs(np.array(null["roots"])-f["roots"])) if null["roots"] else None
        good = max(direct)<=EPS and null["degree"]==2 and min(null["residual"])>=-TOL
        entries.append(dict(null=null,certificate=cert,errors=direct,rival=other,
                            shift=shift,simple=simple,root_error=root_error,passed=bool(good)))
    separation = [max(abs(np.array(f[str(e)]["minimal"])-f[str(e)]["rival"])) for e in (3,4)]
    check(abs(separation[1]-f["gap"]**4)<1e-10 and separation[0]<1e-10,"rival")
    return dict(index=i,grids=entries,delta=delta,separation=separation,
                passed=bool(delta<=EPS and all(t["passed"] for t in entries)),
                distinguishes=bool(separation[1]>2*EPS and all(t["rival"][1]>EPS for t in entries)),
                shifted=all(None not in t["shift"] and max(t["shift"])<=EPS for t in entries))

def run():
    phase,low,fore,high = [record(x) for x in ("phase","low","forecast","high")]
    for name,prefix in [("forecast","b069ed76e008bf1683a53a804e55e303963953952146ffba7e69f39cd0df9108"),
                        ("high","c159600f19d69dada63725e7a88ef7df780d7d97c281a40748085326c13ed951")]:
        check(digest(name+"305.json")==prefix,"changed record")
    check(len(low["rows"])==len(high["rows"])==len(fore["forecasts"])==18,"population")
    cal = [fit for table in (low,high) for row in table["rows"] for fit in row]
    meta = [s for table in (low,high) for group in table["grids"] for s in group]
    check(all(low["rows"][i][j]["r"]==high["rows"][i][j]["r"]
              for i in range(18) for j in range(2)),"level mismatch")
    check(all(s["blank"] is not None for group in high["grids"] for s in group),"blank")
    checks = dict(maxfit=max(t["res"] for t in cal),kernel=max(t["kernel"] for t in cal),
                  basis=max(s["basis"] for s in meta),points_per_level=sum(s["points"] for s in meta),
                  fast=max(s["fast"] for t in cal for s in t["readings"]))
    rows = [score(i,fore["forecasts"],low,high) for i in range(18)]
    fits = sum(t["passed"] for t in rows)
    split = sum(t["passed"] and t["distinguishes"] for t in rows)
    shifted = sum(t.get("shifted",False) for t in rows)
    valid = (checks["maxfit"]<1e-6 and checks["kernel"]<1e-7 and checks["basis"]<1e-9
             and checks["fast"]<1e-9 and max(t["delta"] for t in rows)<=EPS)
    misses = [k for k,x in phase["cases"].items() if not x["passed"]]
    # Audit the discrete sampling condition exactly without changing the grade.
    alias = {}
    for n in (521,601,lcm(521,601)):
        alias[n] = [[a,b] for a in range(41) for b in range(-40,41)
                    if a+abs(b)<=40 and (a or b>0) and (23*a+19*b)%n==0]
    return dict(spatial_pass=valid and fits>=17 and shifted<=9 and split>=1,
                phase_pass=phase["passed"],phase_misses=misses,aliases=alias,
                calibration=checks,fits=fits,split=split,shifted=shifted,
                inputs={x:digest(x+"305.json") for x in ("phase","low","forecast","high")},
                rows=rows)


if __name__=="__main__":
    data = run()
    print({k:v for k,v in data.items() if k not in ("inputs","rows")})
    dest = Path("score305.json")
    raw = (json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    if sys.argv[1:]==["--write"]:
        with dest.open("xb") as f:
            f.write(raw)
    else:
        check(sys.argv[1:]==["--check"] and dest.read_bytes()==raw,"replay")
    print(digest(dest))

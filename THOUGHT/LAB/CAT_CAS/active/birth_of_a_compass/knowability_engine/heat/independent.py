"""Second implementation without the measurement, fit or Arb libraries.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
U,A,N,B = 8192,24,1<<21,1<<320
getcontext().prec = 180


def require(x):
    if not x:
        raise ValueError("independent certificate mismatch")


def atan(k):
    return sum(D((-1)**j)/(k**(2*j+1)*(2*j+1)) for j in range(160))


pi = 16*atan(5)-4*atan(239)


def word(x):
    return int((B*x).to_integral_value())


def tables():
    for j in (1,2):
        q = (-4*pi*pi/(A*j*U)).exp()
        yield ([word(q**(2048*n)) for n in range(1025)],
               [word(q**n) for n in range(2048)])


(X,x),(Y,y) = tables()


def hot(n):
    i,j = divmod(n,2048)
    return X[i]*x[j]//B,Y[i]*y[j]//B


def params(t):
    z = D(A*U)/t
    k = (4*z-1)/(2*z-1)
    scale = pi*D(t).sqrt()/(A*U)
    u = word(-2*scale*k*z.exp())
    v = word(scale*(2*z).exp())
    cold = {n:word(k*z.exp())*word((-n*z).exp())-
            word((2*z).exp())*word((-2*n*z).exp()) for n in range(1,9)}
    return u,v,cold


def norms(t):
    # Prime discriminants, one orientation of each reduced form.
    for a in range(1,isqrt(t//3)+1):
        for b in range(1,a+1,2):
            c = (t+b*b)//(4*a)
            if 4*a*c-b*b==t and a<=c:
                yield a,b,c


def trace(t,f):
    a,b,c = f
    p = q = 0
    counts = [0]*129
    # Enumerate both signs in completed-square coordinates then divide by two.
    for y0 in range(-isqrt(4*a*N//t),isqrt(4*a*N//t)+1):
        lim = isqrt(4*a*N-t*y0*y0)
        start = -lim+(b*y0+lim)%(2*a)
        for s in range(start,lim+1,2*a):
            n = (s*s+t*y0*y0)//(4*a)
            if n:
                u,v = hot(n)
                p += u
                q += v
                if n<=128:
                    counts[n] += 1
    row = [p,q]+counts[1:]
    require(all(n%2==0 for n in row))
    return tuple(n//2 for n in row)


def raw(values,factor):
    u,v,c = factor
    return Q(u*values[0]+v*values[1]+sum(z*values[n+1] for n,z in c.items()),B*B)


def delta(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def norm1(t,fix):
    u,v,c = params(t)
    total = 0
    for n in range(1,N+1):
        p,q = hot(n)
        z = u*p+v*q+c.get(n,0)
        total += abs(z-B*B*fix.get(n,0)) if n in fix else abs(z)
    return Q(total,B*B)


def threshold(total,signal):
    i = 0
    while signal*(1<<i)<=total:
        i += 1
    return i


def run():
    def load(file):
        return json.loads((ROOT/(file+".json")).read_text())
    notes = load("decisions")
    messages = {r["key"]:tuple(map(Q,r["observed"])) for r in load("observed")}
    results = []
    for key,record in zip(load("key"),load("audit")):
        ids = key["truth"]
        t = key["fields"][1]["d"]
        values = params(t)
        fs = list(norms(t))
        zero = trace(t,fs[0])
        rows = [delta(zero,trace(t,f)) for f in fs[1:]]
        require(rows[-1]==messages[ids["one"]])
        require([str(raw(row,values)) for row in rows]==record["checks"]["residuals"])
        detail = dict(target=t,independent_residuals=len(rows))
        cal = next((r for r in notes["calibrations"] if r and r["target"]==t),None)
        if cal:
            fix = dict(zip(cal["addresses"],map(Q,cal["correction"])))
            def score(row):
                return raw(row,values)-sum(z*row[n+1] for n,z in fix.items())
            require(all(score(row)==0 for row in rows))
            total = norm1(t,fix)
            a,b = map(Q,cal["norm1"])
            require(a<=total<=b)
            thresholds = {}
            for label in ("two","tiny"):
                name = ids[label]
                s = score(messages[name])
                require(s>0 and s==Q(notes["tests"][name]["score"]))
                thresholds[label] = threshold(total,s)
            detail.update(norm1=str(total),bits=thresholds)
            print("Sensitivity",float(total),thresholds)
        else:
            for proof in record["checks"]["obstructions"]:
                a,b = (rows[fs.index(tuple(f))-1] for f in proof["forms"])
                require(a[2:]==b[2:] and raw(a,values)!=raw(b,values))
        results.append(detail)
    return results


if __name__=="__main__":
    value = run()
    path = ROOT/"independent.json"
    if sys.argv[1:]==["--record"]:
        with path.open("x") as out:
            out.write(json.dumps(value,sort_keys=True,indent=2)+"\n")
    else:
        require(sys.argv[1:]==["--check"] and json.loads(path.read_text())==value)
    print("Independent arithmetic verified every target residual.")

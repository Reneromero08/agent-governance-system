"""Make supplemental forecasts and the 127 bias response without any grading coefficient.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bias228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from math import pi, log, sin
import numpy as np

from joint228 import PACKETS, P
from peel227 import HERE, SCALE, digest, encoded, grid, lock, mode, need, overtones, save
from harmonic224 import correction

TARGETS = (31,47,53,79,83,127,163)
NEAR = ((2,5),(7,2),(3,4),(11,2),(5,3),(2,7),(13,2))
COUNTS = (2000,8000,31678)
BIASES = (0,.01,.03,.1,.3,1.,3.,10.)
K = 128
I = P.index(127)


def all_higher(t,x):
    need(max(abs(x))<=2.5,"Unstable reference-free local roots")
    out = np.zeros_like(t)
    for q,a in zip(P,x,strict=True):
        z = np.exp((-1.4-1j*t)*log(q))
        out -= np.log(np.abs(1-a*z+z*z))+a*z.real
    return out


def ablate(t,y):
    rows = {}
    for count in COUNTS:
        n = np.arange(count)
        v = pi*n/(count-1)
        for label,co in (("uniform",[1]),("hann",[.5,.5]),
                        ("bh",[.35875,.48829,.14128,.01168])):
            w = sum(c*np.cos(k*v) for k,c in enumerate(co))
            w[1:] *= 2
            w /= w.sum()
            q = np.array([2,3,5,7,127])
            A = 2*(q**1.4)[:,None]*np.cos(np.outer(np.log(q),t[:count]))*w
            a = A@y[:count]
            b = None
            if max(abs(a[:4]))<=2.5:
                b = float(a[-1]-A[-1]@overtones(t[:count],a))
            rows[label+str(count)] = [float(a[-1]),b]
    return rows


def series():
    out = []
    for q in P[:4]:
        terms = []
        for k in range(2,K+1):
            def H(x):
                return (sin(80*pi*x)/(10560*sin(pi*x/132)))**6
            d = k*log(q)
            terms.append((127/q**k)**1.4*(H(d-log(127))+H(d+log(127)))/k)
        out.append(terms)
    return out


def pair(curve,item,u):
    # Exact two-level perturbation decomposes into the sign vector and a constant.
    b = u*1e-6
    v = np.array(item["baseline"])-np.arctanh(b)*np.array(curve["signed"])
    v -= .5*np.log1p(-b*b)*np.array(curve["constant"])
    need(max(abs(v[:4]))<=2.1,"Power sum bound")
    s = 0
    for x,terms in zip(v[:4],curve["series"],strict=True):
        f,g = 2,x
        for term in terms:
            f,g = g,x*g-f
            s += term*g
    return float(v[-1]),float(v[-1]-s)


def run(write):
    src = {n:digest(lock(n)) for n in ("BIAS_PLAN228.md","peel227.py","harmonic224.py")}
    src["bias228.py"] = digest((HERE/"bias228.py").read_bytes())
    t,M,_ = grid(80)
    signs = np.sign(np.cos(t*log(127)))
    need(np.all(abs(signs)==1),"Two-level perturbation")
    A = M[[0,1,2,3,I]]
    curve = dict(signed=(A@signs).tolist(),constant=A.sum(axis=1).tolist(),series=series())
    rows = {}
    for name in PACKETS:
        raw = (HERE/name).read_bytes()
        src[name] = digest(raw)
        y = np.array([int(n)/SCALE for n in raw.splitlines()])
        x = M@y
        four = M@(y-overtones(t,x))
        every = M@(y-all_higher(t,x))
        def per(p):
            idx = P.index(p)
            near = {str(q**k):float(correction(10560,6,p,q,k,x[P.index(q)])) for q,k in NEAR}
            return dict(raw=float(x[idx]),four=float(four[idx]),every=float(every[idx]),near=near)
        row = dict(baseline=(A@y).tolist(),targets={str(p):per(p) for p in TARGETS},
                   windows=ablate(t,y))
        tests = {}
        for u in sorted({s*m for s in (-1,1) for m in BIASES}):
            a,b = pair(curve,row,u)
            ys = y-np.log1p(u*1e-6*signs)
            actual = A@ys
            corrected = A[-1]@(ys-overtones(t,actual))
            need(abs(actual[-1]-a)<1e-10 and abs(corrected-b)<1e-10,"Bias response")
            tests[str(u)] = [a,b]
        row["bias"] = tests
        rows[name] = row
    raw = encoded(dict(inputs=src,curve=curve,rows=rows))
    save("bias228.json",raw,write)
    print("Locked supplemental forecasts",digest(raw))


if __name__=="__main__":
    run(mode())

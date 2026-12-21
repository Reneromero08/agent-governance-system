"""Two odd views predict mixed products before opening the even archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh predict286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from pathlib import Path
from itertools import combinations
from math import atan2, sin, sqrt
import json

import numpy as np

from design282 import check, pin, save
from transfer252 import packet, evaluate, moments, read, U

P = (2+1j,3+2j,4+1j)
N = (5,13,17)
PAIRS = list(combinations(range(3),2))
ANG = (4,8)
M = [complex(a,b) for a in range(2,24) for b in range(1,a) if a*a+b*b<=529]
T = 2048
FILES = ["PLAN286.md","predict286.py","sealed252.json","first272.json","trials271.json",
         "dense251.txt","transfer252.py","quiet251.py","curiosity251.py","design282.py"]


def load(path):
    return json.loads(Path(path).read_bytes())


def norm(z):
    return int((z*z.conjugate()).real)


def weight(k,z):
    return sin(k*atan2(z.imag,z.real))/sin(k*atan2(1,2))


def fold(z):
    a,b = abs(z.real),abs(z.imag)
    check(a*b and a!=b,"axis")
    return M.index(complex(max(a,b),min(a,b))), (1 if z.real*z.imag*(a-b)>0 else -1)


def mixed(z):
    return sum(norm(z)%n==0 for n in N)>=2


def gas(tape,old):
    check(packet(tape)==old["digest"],"tape")
    x,q = [read(w,tape,b) for w,b in moments()]
    mu = [float(x)/2]
    delta = [sqrt(float(2*q-x*x))/2]
    for p in N[1:]:
        row = evaluate(p,tape)
        check(row==old["terms"][str(p)]["primary"],"sealed split")
        mu.append(row["total"]/(2*U))
        delta.append(row["gap"]/(2*U))
    return dict(mu=mu,d=delta)


def render(data,keep,ns):
    # Borrow and blank the mixed entries before forming either packet.
    before = data.tobytes()
    hidden = [i for i,z in enumerate(M) if not keep[i]]
    held = data[:,hidden].copy()
    data[:,hidden] = 0
    try:
        F = np.exp(-.5*np.outer(3+1j*np.arange(T),np.log(np.array(ns)/5)))
        streams = []
        for k in ANG:
            C = np.zeros((len(ns),len(data)))
            for i,z in enumerate(M):
                if keep[i]:
                    C[ns.index(norm(z))] += weight(k,z)*data[:,i]
            streams.append(F@C)
        return np.array(streams)
    finally:
        data[:,hidden] = held
        check(data.tobytes()==before,"tape restoration")


def invert(streams,ns,keep):
    # Public shell locations. Only the two complex packets enter here.
    F = np.exp(-.5j*np.outer(np.arange(T),np.log(np.array(ns)/5)))
    y = np.hstack(streams)
    raw,_,rank,sv = np.linalg.lstsq(F,y,rcond=1e-12)
    check(rank==len(ns),"shell rank")
    residual = float(np.max(np.abs(F@raw-y)))
    coeff = np.stack(np.hsplit(raw*np.array(ns)[:,None]**1.5/5**1.5,2))
    recovered = {}
    for n in [*N,*(p*p for p in N),125]:
        modes = [m for i,m in enumerate(M) if keep[i] and norm(m)==n]
        A = np.array([[weight(k,z) for z in modes] for k in ANG])
        v,_,r,_ = np.linalg.lstsq(A,coeff[:,ns.index(n)],rcond=1e-12)
        check(r==len(modes),"angular rank")
        recovered.update(zip(modes,v.real,strict=True))
    def W(z):
        i,orientation = fold(z)
        return recovered[M[i]]*orientation
    a = P[0]
    r = np.stack([W(p) for p in P],axis=1)
    check(np.min(abs(r))>1e-10 and np.max(abs(r[:,0]-1))<1e-8,"anchor")
    mu = np.stack([W(p*p) for p in P],axis=1)/(2*r)
    scale = W(a**3)-3*mu[:,0]**2+2
    closure = W(a**3)+W(5*a)-W(a*a)**2+1
    output = []
    for u,w,d2,err in zip(mu,r,scale,closure,strict=True):
        output.append(dict(mu=u.tolist(),ratios=w.tolist(),scale=float(d2),
                           d=(w*sqrt(d2)).tolist() if d2>0 else None,closure=float(err)))
    return output,dict(shells=rank.item() if hasattr(rank,"item") else rank,
                       condition=float(sv[0]/sv[-1]),residual=residual,
                       imaginary=float(np.max(abs(coeff.imag))))


def predictions(v):
    u,d = v["mu"],v["d"]
    r = v.get("ratios") or [x/d[0] for x in d]
    odd,even = [],[]
    for i,j in PAIRS:
        for sign in (1,-1):
            odd.append(r[i]*u[j]+sign*r[j]*u[i])
            even.append(u[i]*u[j]+sign*d[i]*d[j] if d else None)
    return dict(odd=odd,even=even)


def run():
    check(pin("PLAN286.md")=="2a25a1b2eaf0a2e2598056cffa5387cced9753c98f7ee08089478b3dd8be7f2b","plan")
    sealed = load("sealed252.json")
    check(all(pin(k)==v for k,v in sealed["inputs"].items()),"provenance")
    tapes = [list(map(int,r.split())) for r in Path("dense251.txt").read_text().splitlines()]
    g = [gas(t,r) for t,r in zip(tapes,sealed["rows"],strict=True)]
    rows = load("first272.json")["rows"]+load("trials271.json")["rows"]
    check([r["id"] for r in rows]==list(range(76)) and len(g)==76,"76 levels")
    keep = [not mixed(z) for z in M]
    ns = sorted({norm(z) for z in M if not mixed(z)})
    check(all(n not in ns for n in (65,85,221)),"leak")
    data = np.array([r["coefficients"] for r in rows],dtype=float)
    v,info = invert(render(data,keep,ns),ns,keep)
    info["hidden"] = [int(norm(z)) for z in M if mixed(z)]
    out = []
    for r,a,b in zip(rows,g,v,strict=True):
        for view in (a,b):
            view.update(predictions(view))
        out.append(dict(id=r["id"],seed=r["seed"],gas=a,angular=b))
    return dict(inputs={f:pin(f) for f in FILES},info=info,rows=out)


if __name__=="__main__":
    d = run()
    print(d["info"],"abstentions",sum(r["angular"]["d"] is None for r in d["rows"]))
    save("sealed286.json",d)

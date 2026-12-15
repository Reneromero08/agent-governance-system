"""Diagnose the finite projection error after grading, using clean wave controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh spill256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from pathlib import Path
import numpy as np

from frontier255 import support,D
from atlas256 import norms
from observer256 import parts,rows,point,P,N,U
from thin256 import R,STEPS
from sector256 import kernel,solve,seeds,extend
from transfer252 import discover
from curiosity251 import learn
from grade256 import load,score
from peel227 import lock,need,encoded,digest,mode,save


def signals():
    rr = support()
    lookup = {r:i for i,r in enumerate(rr)}
    links = []
    for n in norms()[1:]:
        t = F(n,5)
        for y in rr:
            if t*y>D:
                break
            links.append((lookup[t],lookup[y],lookup[t*y]))
    first,second,target = np.asarray(links).T
    def formal(C):
        vals = np.zeros(len(rr))
        for n,v in zip(norms(),C,strict=True):
            vals[lookup[F(n,5)]] = v/C[0]
        vals[0] = 0.
        result = np.zeros(len(rr))
        v = result.copy()
        v[0] = 1.
        for j in range(1,10):
            v = np.bincount(target,weights=vals[first]*v[second],minlength=len(rr))
            result += (-1)**(j+1)*v/j
        return result
    return rr,formal


def inspect(indices):
    rr,formal = signals()
    a,b,ang,index,_ = kernel(64,4)
    sig = np.asarray(list(map(float,rr)))
    t = np.arange(N)*STEPS["short"]
    cols = np.cos(.5*np.outer(t,np.log(sig)))
    cols[:,0] = 0.
    atoms = np.asarray(norms(),dtype=float)/5
    wave = np.exp(-.5j*np.outer(t,np.log(atoms)))
    taps = np.array(rows("thin",4)[0])/1e15
    response = (taps@cols)/sig**2
    loc = [rr.index(z) for z in R]
    h,d,l = map(float,discover(P,64))
    def read(z):
        s,q,hp,g = z
        tilt = hp/h
        gap = (2*q-s*s)**.5
        total = (g-l*s*tilt)/d
        return [round((total+j*gap*tilt)*U/2) for j in (1,-1)]
    ticks = lambda z:[int(round(t*U)) for t in z]
    levels = seeds()
    prior = load("sector256.json")["rows"]
    clean = [list(map(int,s.split())) for s in lock("short256.txt").splitlines()]
    grades = load("regrade256.json")["rows"][:76]
    out = []
    for i in indices:
        w,err = solve(levels[i],26,62,256)
        need(max(err)<1e-8,"Solve")
        tab = extend(w,31,q=228)
        C = np.bincount(index,weights=ang*tab[a,b])
        damped = C/C[0]/atoms**2
        v = wave@damped
        dynamic = max(clean[i])-min(clean[i])
        raw = np.log(abs(v))
        need(np.max(np.abs(raw-raw[0]-np.asarray(clean[i])/U))<5e-11,"Magnitude")
        z = formal(C)
        zz = z[loc]
        need(ticks(zz)==prior[i]["line_ticks"],"Log coefficients")
        u = np.array([float(v) for v in parts(clean[i],P,("thin",4))])
        need(max(abs(x-y) for x,y in zip(read(u),point(clean[i],P,("thin",4))))<=2,"Scale")
        truth = zz.copy()
        for j,(_,s,c) in enumerate([learn(64)[1],learn(64)[2]]):
            truth[j] = (truth[j]-float(c))/float(s)
        effects = response*z
        large = sig>64
        residual = u-truth
        tail = effects[:,large].sum(axis=1)
        top = sorted(np.flatnonzero(large),key=lambda j:-abs(effects[3,j]))[:4]
        other = u.copy()
        other[3] = truth[3]
        j = top[0]
        solutions = dict(input=u,formal=truth,replaceG=other,
                         dropLeader=u-effects[:,j],dropBand=u-tail)
        rec = dict(id=i,span=dynamic,departure=round(max(abs(v-1))*U),
             minimum=round(min(abs(v))*U),sumabs=round(sum(abs(damped[1:]))*U),
             formal=ticks(truth),shift=ticks(residual),tail=ticks(tail),
             outside=ticks(residual-tail),
             leaders=[dict(ratio=str(rr[k]),effect=ticks(effects[:,k])) for k in top],
             grades={key:score(read(co),grades[i]["ref"]) for key,co in solutions.items()})
        out.append(rec)
    return out


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("sector256.json","sector256.py","regrade256.json",
           "frontier255.py","atlas256.py","observer256.py","grade256.py","curiosity251.py",
           "transfer252.py","thin256.py","short256.txt")}
    src["spill256.py"] = digest(Path(__file__).read_bytes())
    v = inspect(range(76))
    print([(r["id"],r["span"],r["departure"]) for r in v if 5*r["span"]>6*U])
    for k in v[0]["grades"]:
        print(k,max(r["grades"][k]["worst"] for r in v),
              [r["id"] for r in v if r["grades"][k]["state"]!="pass"])
    save("spill256.json",encoded(dict(inputs=src,rows=v)),write)

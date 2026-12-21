"""Four Gaussian prime pairs, odd orientations and separately projected even products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint277.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a common pairing against independently fitted even modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived 76 levels only, no spectral search
OFF-FRAME: resolves numeric coordinates of a parity pair at a shared spectral parameter
"""
import json
from itertools import combinations, combinations_with_replacement
from math import cos, log, sqrt
from pathlib import Path
import numpy as np
from even277 import measure
from sample242 import seeds
from grade251 import BOXES
from transfer252 import moments, read, evaluate, packet, NOISE, U
from peel227 import need, digest, encoded, mode

PR = (2+1j,3+2j,4+1j,5+2j)
N = (5,13,17,29)
E = list(combinations_with_replacement(range(4),2))
SHIFT = [round(NOISE*cos(j*log(25)/4)) for j in range(1535)]
INPUTS = ("first272","trial270","trials271","sealed252","earlier_cosine252",
          "later_cosine252")
FILES = tuple(k+".json" for k in INPUTS)+BOXES+("dense251.txt","PLAN277.md",
          "joint277.py","even277.py","levels240.py","picard230.py","transfer252.py")


def load(name):
    return json.loads(Path(name+".json").read_bytes())["rows"]


def canon(z):
    return tuple(sorted((abs(int(z.real)),abs(int(z.imag))),reverse=True))


def forecast(x,mult,saved):
    before = digest(encoded(x))
    for i,d in enumerate(SHIFT):
        x[i] += mult*d
    try:
        s,q = (read(w,x,b) for w,b in moments())
        if 2*q <= s*s:
            return None
        t = [evaluate(p,x) for p in N[1:]]
        if not mult:
            need(all(a==saved["terms"][str(p)]["primary"]
                     for a,p in zip(t,N[1:],strict=True)),"sealed reader")
        sums = [float(s)]+[a["total"]/U for a in t]
        gaps = [sqrt(float(2*q-s*s))]+[a["gap"]/U for a in t]
        return [sums,gaps]
    finally:
        for i,d in enumerate(SHIFT):
            x[i] -= mult*d
        need(before==digest(encoded(x)),"restoration")


def odd():
    modes = [(a,b) for a in range(2,24) for b in range(1,a) if a*a+b*b<=529]
    earlier = load("first272")
    for a,b in zip(earlier,load("trial270"),strict=True):
        need(a["seed"]==b["seed"],"first seeds")
        a["r"] = b["r"]
    data = earlier+load("trials271")
    tapes = [list(map(int,line.split())) for line in Path("dense251.txt").read_bytes().splitlines()]
    forecasts = []
    for i,(w,x,g,seed) in enumerate(zip(data,tapes,load("sealed252"),seeds(),strict=True)):
        need(i==w["id"] and w["seed"]==seed and packet(x)==g["digest"],"packet")
        coeff = dict(zip(modes,map(float,w["coefficients"]),strict=True))
        vals = [coeff[canon(p)] for p in PR]
        need(vals[0]==1 and all(vals),"odd reference")
        # Unit Fourier responses of each conjugate difference are
        # proportional to the four odd coefficients. Retain only signs.
        signs = [1 if v>0 else -1 for v in vals]
        f = [forecast(x,m,g) for m in (0,1,-1)]
        forecasts.append(dict(id=i,r=w["r"],seed=seed,signs=signs,gas=f))
    need(len(forecasts)==76,"coverage")
    return forecasts


def reference(w,old,new):
    need(old["seed"]==w["seed"]==new["seed"],"reference identity")
    z = list(PR)+[PR[i]*PR[j] for i,j in E]+[PR[0]*PR[1]*PR[2]]
    targets = list(map(canon,z))
    need(len(set(targets))==15,"distinct targets")
    c,fit,proj,rad = measure(w["r"],targets)
    vals = dict(zip(targets,c.tolist(),strict=True))
    boxes = [(old,[(2,1),(4,3),(3,2),(7,4)],1),
             (new,[(2,1),(4,3),(4,1),(7,6),(5,2),(9,8)],0)]
    misses = []
    for row,keys,start in boxes:
        for key,(lo,hi) in zip(keys,row["coefficients"][start:],strict=True):
            if not lo<=U*vals[key]<=hi:
                misses.append(list(key))
    tau = np.zeros((4,4))
    for (i,j),v in zip(E,c[4:-1],strict=True):
        tau[i,j] = tau[j,i] = 2*(v+int(i==j))
    K = 2*tau-4*np.outer(c[:4],c[:4])
    need(K[0,0]>0,"bad pivot")
    predicted = np.outer(K[0],K[0])/K[0,0]
    cubic = c[-1]-sum(c[i]*tau[j,k]/2 for i,j,k in ((0,1,2),(1,2,0),(2,0,1)))+2*np.prod(c[:3])
    need(np.isfinite(c).all(),"nonfinite")
    return dict(id=w["id"],coeff=c.tolist(),fit=fit,proj=proj,rad=rad,misses=misses,
                rank_error=float(abs(K-predicted).max()),cubic=float(cubic))


def run():
    pins = {p:digest(Path(p).read_bytes()) for p in FILES}
    pred = odd()
    seal = digest(encoded(pred))
    print("Forecast digest",seal,flush=True)
    old = sum((load(k[:-5]) for k in BOXES),[])
    new = load("earlier_cosine252")+load("later_cosine252")
    rows = []
    for w,a,b in zip(pred,old,new,strict=True):
        rows.append(reference(w,a,b))
        if len(rows)%10==0:
            print("Projected",len(rows),flush=True)
    need(seal==digest(encoded(pred)),"forecast changed")
    return dict(pins=pins,seal=seal,pred=pred,rows=rows)


if __name__=="__main__":
    write = mode()
    result = run()
    dest = Path("joint277.json")
    if write:
        with dest.open("xb") as f:
            f.write(encoded(result))
    saved = json.loads(dest.read_bytes())
    for k in ("pins","seal","pred"):
        need(saved[k]==result[k],k)
    for a,b in zip(saved["rows"],result["rows"],strict=True):
        for k in ("id","misses"):
            need(a[k]==b[k],k)
        for k in ("coeff","rank_error","fit","rad","proj","cubic"):
            need(np.allclose(a[k],b[k],atol=1e-9,rtol=0),k)
    print("Replayed",len(result["rows"]))

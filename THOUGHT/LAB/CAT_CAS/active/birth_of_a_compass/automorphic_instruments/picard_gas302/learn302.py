"""Integer relation induction using only filtered complex samples.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
from itertools import product,combinations
from math import prod
from pathlib import Path
import json
import numpy as np

P=(5,13,17,29)
M=P[2]*P[3]
PAIRS=tuple(combinations(P,2))


def decode(packet,name):
    ns=packet[name+"N"]
    t=np.array(packet["t"])
    phase=np.exp(-.5j*np.outer(t,np.log(ns)))
    y=np.array([np.array(r["re"])+1j*np.array(r["im"]) for r in packet[name]]).T
    basis=np.vstack((phase.real,phase.imag))
    u,_,rank,_=np.linalg.lstsq(basis,np.vstack((y.real,y.imag)),rcond=None)
    err=float(np.max(np.abs(phase@u-y)))
    cond=float(np.linalg.cond(phase))
    if not (rank==len(ns) and cond<100 and err<1e-9):
        raise ValueError("sensor resolution")
    return [dict(zip(ns,row.tolist(),strict=True))
            for row in (u.T*np.array(ns)**(packet["sigma"]/2))],dict(err=err,cond=cond)


def cubic(t):
    i,j,k=t
    return [(i,j,k),(i,j*k),(j,i*k),(k,i*j)]


def quartic():
    a,b,c,d=P
    return [P]+[(i*j,)+tuple(k for k in P if k not in (i,j)) for i,j in PAIRS]+[
        (a*b,c*d),(a*c,b*d),(a*d,b*c)]


def features(x,terms):
    return np.array([prod(x[k] for k in t) for t in terms])


def search(x):
    # Enumerate all integer laws before opening fresh samples.
    t=cubic(P[:3])
    y=np.array([r[prod(P[:3])] for r in x])
    h=np.array([features(r,t) for r in x])
    q=np.array(list(product(range(-2,3),repeat=len(t))))
    e=np.max(np.abs(q@h.T-y),axis=1)
    c=q[e<1e-5]
    s=quartic()
    h=np.array([features(r,s) for r in x])
    q=np.array([r for r in product((-1,0,1),repeat=len(s)) if next((z for z in r if z),0)>0])
    e4=np.max(np.abs(q@h.T),axis=1)
    allq=q[e4<1e-5]
    useful=allq[np.any(allq[:,[i for i,z in enumerate(s) if M in z]]!=0,axis=1)]
    return dict(cubic=c.tolist(),quartic=allq.tolist(),useful=useful.tolist(),
                cubicTerms=t,quarticTerms=s,search=[len(e),len(e4)],
                nearestMiss=[float(min(z[z>=1e-5])) for z in (e,e4)])


def forecast(x,m,laws):
    if any(n%d==0 for d in (493,1105,2465) for n in x):
        raise ValueError("target in support")
    v=np.array(laws["useful"])
    def equations(z):
        return v@features({**x,M:z},quartic())
    b=equations(0.)
    a=equations(1.)-b
    denom=float(a@a)
    if not denom>0:
        raise ValueError("underdetermined")
    missing=-float(a@b)/denom
    r={**x,M:missing}
    targets=[missing]+[float(np.dot(laws["cubic"][0],features(r,cubic(triple))))
                         for triple in (P[:3],(P[0],P[2],P[3]))]
    return dict(m=m,singles=[x[p] for p in P],pairs=[r[i*j] for i,j in PAIRS],
                values=targets,denom=denom,discrepancy=float(np.max(abs(equations(missing)))))


def run():
    packet=json.loads(Path("packet302.json").read_bytes())
    cal,old=decode(packet,"train")
    laws=search(cal)
    sham=search([{**r,377:u[377]} for r,u in zip(cal,cal[1:]+cal[:1],strict=True)])
    new,quality=decode(packet,"test")
    ready=len(laws["cubic"])==1 and len(laws["useful"])>0
    out=[forecast(x,r["m"],laws) for x,r in zip(new,packet["test"],strict=True)] if ready else []
    return dict(laws=laws,sham=sham,train=old,test=quality,calls=out)

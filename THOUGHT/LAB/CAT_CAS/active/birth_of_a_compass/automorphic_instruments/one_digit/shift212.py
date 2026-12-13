"""Predict withheld Hecke weights and local error from the same eleven public observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import exp
from unittest.mock import patch

import numpy as np

from band212 import check, committed, finish, options, pins, require
from choose188 import blind_map, loan
import reflect212 as joint
from reflect212 import design

LAST = 224
P = tuple(n for n in range(2,LAST+1) if all(n%p for p in range(2,n)))
ENDPOINTS = (75,84,92,100,108)
ARMS = {str(d):(d,LAST,109) for d in ENDPOINTS} | {
    "primary":(92,192,109), "short":(92,152,109), "free":(92,192,137), "original":(75,152,109)}
NEW = (137,139,149,151,157,163)
PROBES = tuple(p for p in P if 109<=p<=163)
SRC = ("shift212.py","SHIFT212.md","reflect212.py","four208.py","pairbox206.py","choose188.py",
       "forecast206.py","../hidden_41/design.py","eleven.json","extension.json")


def offsets(name):
    if name == "original":
        return joint.EXTRA
    return tuple(round(21+(ARMS[name][0]-21)*j/25) for j in range(26))


def turning(d):
    return 53*exp(d/100)


def system(x, start, h, dk, prior):
    # Use the original recurrence, then take its leading rows and columns.
    size = len(x)-1
    a, g = joint.hecke(np.pad(x[:-1],(0,len(P)-size)))
    a, g = a[:h.shape[1]], np.ascontiguousarray(g[:h.shape[1],:size])
    z = h+x[-1]*dk
    b = design.both(z)
    floor = 1e-11*float(joint.FLOORS["primary"])*(1+design.both(np.abs(z*a).sum(axis=1)))
    m = np.column_stack((b@g,design.both(dk)@a))
    jac = np.vstack((m/floor[:,None],np.diag(prior)))
    rhs = np.r_[-(b@a)/floor,(start-x)*prior]
    scale = np.linalg.norm(jac,axis=0)
    require(np.isfinite(scale).all() and np.min(scale)>0,"Empty column")
    return jac,rhs,scale


def solve(weights,h,dk,tail):
    start = np.r_[weights,0.]
    x = start.copy()
    n = len(x)
    prior = np.r_[np.full(11,np.sqrt(3)*2e6),np.zeros(tail-11),np.ones(n-tail-1),0.]
    require(not start[tail:].any() and len(prior)==n and h.shape[0]==122,"Design")
    trace = []
    faults = []
    for _ in range(3):
        j,b,s = system(x,start,h,dk,prior)
        y,_,rank,sv = np.linalg.lstsq(j/s,b,rcond=None)
        step = y/s
        x += step
        require(np.isfinite(x).all(),"Nonfinite estimate")
        trace.append(dict(rank=int(rank),condition=float(sv[0]/sv[-1]) if sv[-1] else None,
                          dr=float(x[-1]),step=float(max(abs(step))),residual=float(max(abs(j@step-b)))))
    j,b,s = system(x,start,h,dk,prior)
    pinv,_,rank,_ = np.linalg.lstsq(j/s,np.eye(len(b)),rcond=None)
    inverse = pinv/s[:,None]
    if rank!=n or any(t["rank"]!=n for t in trace):
        faults.append("rank")
    if any(abs(t["dr"])>=1e-6 for t in trace):
        faults.append("dr")
    cells = float(max(abs(x[:11]-start[:11]))*2e6)
    if cells>1:
        faults.append("cell")
    # Each term is the support of an independent symmetric error box
    # under the final tangent map. The correction is not a fourth update.
    parts = np.column_stack((np.abs(inverse@b),np.abs(inverse[:,:61]).sum(axis=1),
                             np.abs(inverse[:,61:72]).sum(axis=1)*np.sqrt(3),
                             np.abs(inverse[:,61+tail:-1]).sum(axis=1)*2))
    require(np.isfinite(parts).all(),"Nonfinite sensitivity")
    components = {str(p):v.tolist() for p,v in zip(P[:n-1],parts[:-1],strict=True) if p in PROBES}
    return dict(weights=x[:-1].tolist(),trace=trace,cell_fraction=cells,rank=int(rank),
                faults=faults,box=components,identity_defect=float(abs(inverse@j-np.eye(n)).max()))


def predict(job):
    packet,ext = job
    x,receipt = loan([v/1e6 for v in packet])
    fit = ext["fits"]["11"]
    require(fit["pairs"]==46 and len(x)==11 and P[10]==31,"Anchor")
    v = fit["values"]
    r = v["r"]
    start = np.r_[x,[v[str(p)] if p<=89 else 0. for p in P[11:]]]
    pre = joint.sites(r)[:35]
    union = sorted({j for k in ARMS for j in offsets(k)})
    u = np.r_[pre,np.log(2*np.pi*53/r)+np.array(union)/100]
    require(len(set(u))==len(u),"Duplicate reflection pair")
    h,dk = design.kernel(u,r)
    result = {}
    for name,(d,terms,q) in ARMS.items():
        seq = offsets(name)
        require(len(set(seq))==len(seq)==26 and seq[-1]==d,"Endpoint")
        ids = [*range(35),*(35+union.index(j) for j in seq)]
        rows = np.r_[ids,np.array(ids)+len(u)]
        size = sum(p<=terms for p in P)
        result[name] = solve(start[:size],h[rows,:terms],dk[rows,:terms],P.index(q))
    return dict(receipt=receipt,r=r,union=len(u),answers=result)


def run(args):
    committed("eleven","extension")
    src = pins(*SRC)
    jobs = list(zip(check("eleven.json")["packets"],check("extension.json")["rows"],strict=True))
    require(len(jobs)==35 and 1<=args.workers<=4 and PROBES[4:]==NEW,"Panel")
    with patch.multiple(joint,LAST=LAST,P=P),patch.object(design,"LAST",LAST):
        rows = blind_map(predict,jobs,args)
    for k in ARMS:
        group = [r["answers"][k] for r in rows]
        print(k,"faults",sum(bool(v["faults"]) for v in group),"cell fraction",max(v["cell_fraction"] for v in group))
    finish("shift.json",src,args.write,rows=rows,primes=P,designs=ARMS,offsets={n:offsets(n) for n in ARMS},
           turning={str(d):turning(d) for d in ENDPOINTS},probes=PROBES,
           box_order=["correction","floor","public","tail"],
           scope="Predictions from eleven public inputs and their precursor. Conditional linear sensitivity only.")


if __name__=="__main__":
    run(options(__doc__))

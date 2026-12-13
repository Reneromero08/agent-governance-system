"""Check the accuracy of a numerical left inverse on the actual uncertainty scales.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh residual212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from band212 import check, committed, finish, options, pins, require
import shift212 as shift
from shift212 import joint, design, P, LAST, PROBES, ARMS
from choose188 import blind_map

SOURCES = ("residual212.py","shift212.py","SHIFT212.md","reflect212.py","choose188.py","pairbox206.py",
           "../hidden_41/design.py","shift.json","extension.json","eleven.json")
CUT = Q(3,100)


def integers(z):
    # A common power-of-two denominator, exact for the supplied binary64 entries.
    entries = [float(v).as_integer_ratio() for v in z.ravel()]
    scale = max(b for a,b in entries)
    values = np.array([a*(scale//b) for a,b in entries],dtype=object).reshape(z.shape)
    return values,scale


def enclosure(j,b,inverse,radii):
    """Return d, a weighted bound on |I-BJ| and maximal unweighted entry."""
    n = j.shape[1]
    require(j.shape==inverse.T.shape and len(b)==len(radii)==len(j),"Array sizes")
    a,sa = integers(j)
    m,sm = integers(inverse)
    rhs,sb = integers(np.column_stack((b,radii)))
    # Python integer products, including the cancellation inside B times b.
    d = abs(m@rhs[:,0])+abs(m)@rhs[:,1]
    require(min(d)>0,"A zero majorant needs a separate argument")
    e = abs(np.eye(n,dtype=object)*(sm*sa)-m@a)
    require(all(type(q) is int for q in d) and type(e.max()) is int,"Noninteger dot")
    norms = [Q(v,t*sm*sa) for v,t in zip(e@d,d,strict=True)]
    rho = max(norms)
    return [Q(t,sm*sb) for t in d],rho,Q(e.max(),sm*sa)


def audit(estimate,start,h,dk,tail):
    n = len(start)+1
    x = np.r_[estimate["weights"],estimate["trace"][-1]["dr"]]
    prior = np.r_[np.full(11,np.sqrt(3)*2e6),np.zeros(tail-11),np.ones(n-tail-1),0.]
    j,b,s = shift.system(x,np.r_[start,0.],h,dk,prior)
    mat,_,rank,_ = np.linalg.lstsq(j/s,np.eye(len(b)),rcond=None)
    inv = mat/s[:,None]
    require(rank==n and estimate["identity_defect"]==float(abs(inv@j-np.eye(n)).max()),"Inverse drift")
    public = float(np.nextafter(max(np.sqrt(3),prior[0]/2e6),np.inf))
    require(Q(public)>=Q(prior[0])/2000000,"Cell radius")
    radii = np.r_[np.ones(61),np.full(11,public),np.zeros(tail-11),np.full(n-tail-1,2.),0.]
    d,rho,raw = enclosure(j,b,inv,radii)
    payload = sha256(b"".join(np.asarray(v,dtype="<f8").tobytes() for v in (j,b,inv,radii))).hexdigest()
    result = {}
    for i,p in enumerate(P[:n-1]):
        if p not in PROBES:
            continue
        prior_call = sum(map(Q,estimate["box"][str(p)]))<=CUT
        bound = d[i]/(1-rho) if rho<1 else None
        result[str(p)] = dict(d=float(d[i]),upper=float(bound) if bound is not None else None,
                              original=prior_call,certified=bound is not None and bound<=CUT)
    return dict(input_sha256=payload,rho=float(rho),raw=float(raw),contracting=rho<1,
                defect_limit=str(rho),calls=result)


def run(args):
    committed("shift")
    src = pins(*SOURCES)
    data = check("shift.json")
    jobs = list(zip(check("eleven.json")["packets"],check("extension.json")["rows"],data["rows"],strict=True))
    require(len(jobs)==35 and tuple(data["primes"])==P,"Panel")

    def task(job):
        packet,ext,row = job
        v = ext["fits"]["11"]["values"]
        r = row["r"]
        require(r==v["r"],"Changed anchor")
        start = np.r_[[w/1e6 for w in packet],[v[str(p)] if p<=89 else 0. for p in P[11:]]]
        pre = joint.sites(r)[:35]
        union = sorted({j for name in ARMS for j in data["offsets"][name]})
        u = np.r_[pre,np.log(2*np.pi*53/r)+np.array(union)/100]
        h,dk = design.kernel(u,r)
        result = {}
        for name,(_,n,q) in ARMS.items():
            loc = [*range(35),*(35+union.index(j) for j in data["offsets"][name])]
            ids = np.r_[loc,np.array(loc)+len(u)]
            result[name] = audit(row["answers"][name],start[:sum(p<=n for p in P)],h[ids,:n],dk[ids,:n],P.index(q))
        return result

    args.workers = min(args.workers,3)
    with patch.multiple(joint,LAST=LAST,P=P),patch.object(design,"LAST",LAST):
        rows = blind_map(task,jobs,args)
    addressed = [(i,k,p,x) for i,row in enumerate(rows) for k,item in row.items() for p,x in item["calls"].items()]
    changes = [[i,k,p] for i,k,p,x in addressed if x["original"]!=x["certified"]]
    failed = [[i,k] for i,row in enumerate(rows) for k,x in row.items() if not x["contracting"]]
    limit = max(Q(x["defect_limit"]) for row in rows for x in row.values())
    raw = max(x["raw"] for row in rows for x in row.values())
    print("Unweighted",raw,"scaled",float(limit),"failed",len(failed),"changes",len(changes))
    finish("residual.json",src,args.write,rows=rows,changes=changes,noncontracting=failed,maximum=str(limit),
           raw=raw,certified=sum(x["certified"] for i,k,p,x in addressed),total=len(addressed),
           scope="Exact conditional enclosure of the recorded binary64 tangent equations. "
                 "No assertion of feasibility, accuracy of the nonlinear model, or bounds on omitted physics.")


if __name__=="__main__":
    run(options(__doc__))

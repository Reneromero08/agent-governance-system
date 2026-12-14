"""Separate the lowest odd mode from the frozen spatial packets. No gas labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh modes242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
import numpy as np

from bound235 import load,pins
from levels240 import solve
from peel227 import need,mode,save,encoded
from sample242 import HEIGHTS,POINTS,seeds,physical,pack,gain,SRC as MODEL

SRC = (*MODEL,"sample242.json","forecast242.json","modes242.py")


def split(w):
    # Columns are the individual signed modal contributions at the frozen sites.
    need((w.u[0],w.v[0])==(2,1) and w.coef[0]==1,"First odd mode")
    h = np.array([1 if d==1 else w.k.r/d for d in HEIGHTS])
    basis = w.basis(POINTS)
    radial = w.k(np.outer(h,w.freq))*h[:,None]
    terms = radial[:,None,:]*basis[None,:,:]*w.coef[None,None,:]
    total = terms.sum(axis=2)
    first = terms[:,:,0]
    residual = terms[:,:,1:].sum(axis=2)
    energy = np.sum(terms**2,axis=(1,2))
    norm = lambda x: np.linalg.norm(x,axis=1)
    need(np.all(energy>0) and np.all(norm(total)>0),"Zero energy")
    # Energy share omits cross terms. The relative residual directly measures
    # how accurately the one mode reconstructs the signed four-vector.
    return total,first,residual,norm(first)**2/energy,norm(residual)/norm(total)


def analyze(row):
    w,d = solve(row["seed"],26,62,256)
    v,e = solve(row["seed"],23,56,224)
    main,check = physical(w,70),physical(v,64)
    err = max(np.max(abs(x-y)) for x,y in zip(main,check,strict=True))
    need(max(*d,*e,err)<1e-8 and pack(main)==row["values"]==pack(check),"Spatial drift")
    need(format(err,".3e")==row["error"],"Changed calibration")
    a = gain(w,70)/w.k.r**(2/3)
    total,first,residual,share,relative = split(w)
    need(np.max(abs(total*a-main[1]))<1e-11,"Expansion")
    other = split(v)
    need(max(np.max(abs(x-y)) for x,y in zip((share,relative),other[3:],strict=True))<1e-8,
         "Unstable modal control")
    def integer(m):
        return np.rint(m*100000*a).astype(int)
    low,rest = integer(first),integer(residual)
    need(np.max(abs(low+rest-np.array(row["values"]["amp"])))<=1,"Rounding bound")
    return dict(seed=row["seed"],share=[format(t,".12f") for t in share],
                relative=[format(t,".12e") for t in relative],low=low.tolist(),rest=rest.tolist())


def run(write):
    spatial = load("sample242.json")
    need(spatial["heights"]==list(HEIGHTS) and seeds()==[s["seed"] for s in spatial["rows"]],
         "Packet sequence")
    rows = []
    for i,row in enumerate(spatial["rows"]):
        rows.append(analyze(row))
        if i%10==0:
            print(i,row["seed"],flush=True)
    for i,d in enumerate(HEIGHTS):
        print(d,"median modal share, worst relative error",
              np.median([float(r["share"][i]) for r in rows]),max(float(r["relative"][i]) for r in rows))
    save("modes242.json",encoded(dict(inputs=pins(*SRC),heights=HEIGHTS,rows=rows)),write)


if __name__=="__main__":
    run(mode())

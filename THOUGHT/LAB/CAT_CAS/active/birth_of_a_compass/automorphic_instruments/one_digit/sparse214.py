"""Predict normalized Mellin readings on a sparse grid and repair the first folded frequency.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sparse214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np
from scipy.special import loggamma

from band214 import finish, options, pins, require
from choose188 import blind_map
from forecast198 import BoundedContour, dirichlet_coefficients
from gas196 import POINTS, pairs
from grade_shift212 import product
import shift212 as shift
from shift212 import P, PROBES

HEIGHT = 3.75
LAST = 47
BASE = 15/4096
STRIDES = (5,6,7)
S = np.asarray(POINTS)
SRC = ("sparse214.py","forecast198.py","../prime_observer.py","../spectral_160_170/panel160.py",
       "../spectral_60_70/accurate_wave.py","gas196.py","grade_shift212.py","shift212.py",
       "reflect212.py","choose188.py","four208.py","forecast206.py","pairbox206.py",
       "../hidden_41/design.py","eleven.json","extension.json")


def normal(z,r):
    return ((z+1)*np.log(np.pi)-loggamma((z+1+1j*r)/2)-loggamma((z+1-1j*r)/2))


def profile(w,r,u,contour):
    n = np.arange(1,LAST+1)
    p = tuple(x for x in P if x<=LAST)
    a = dirichlet_coefficients(p,w[:len(p)],limit=LAST)
    y = np.exp(u)
    out = y**1.5*(contour.scaled_k(2*np.pi*np.outer(y,n),r)@(n*a))
    out[0] = 0.
    require(np.isfinite(out).all() and max(abs(out))>0,"Unusable profile")
    return out


def radial(u,b,r,s=S):
    # The factor h cancels in the ratios. Negative samples obey odd reflection.
    moments = (2*np.sinh(np.outer(s-.5,u)))@b
    corr = normal(s,r)
    return (moments[1:]/moments[0])*np.exp(corr[1:]-corr[0])


def read(w,r,h,contour):
    u = np.arange(int(HEIGHT/h)+1)*h
    require(u[0]==0 and u[-1]<=HEIGHT<u[-1]+h,"Height budget")
    b = profile(w,r,u,contour)
    v = radial(u,b,r)
    return v,dict(h=float(h),n=len(u),kernel_entries=len(u)*LAST,
                  lost=[bool(2*np.pi/h-abs(z.imag)<r) for z in S[1:]])


def shifted_ratio(w,z):
    # Local factors at the folded frequency relative to the fixed base.
    q = np.exp(-np.outer([S[0],z],np.log(P[:len(w)])))
    f = 1-q*(np.array(w)-q)
    return np.prod(f[0]/f[1])


def corrections(w,r,omega):
    s = S[-1]
    folded = s-1j*omega
    factor = np.exp(normal(s,r)-normal(folded,r))
    long = factor*shifted_ratio(w[:P.index(157)+1],folded)
    return dict(primary=long,reverse=-long,unit=factor,short=factor*shifted_ratio(w[:11],folded))


def predict(job,contour):
    i,packet,ext = job
    if ext is None:
        return dict(packet=i,abstained=True)
    fit = shift.predict((packet,ext))
    require(fit["union"]==61 and set(fit["answers"])=={"108"},"Placement bank")
    state = fit["answers"]["108"]
    w = state["weights"]
    r = fit["r"]+state["trace"][-1]["dr"]
    omega = r+103
    raw,design = read(w,r,2*np.pi/omega,contour)
    forecasts = dict(raw=pairs(raw))
    terms = corrections(w,r,omega)
    for name,term in terms.items():
        corrected = raw.copy()
        corrected[-1] -= term
        forecasts[name] = pairs(corrected)
    grids = dict(adaptive=design)
    for stride in STRIDES:
        name = "step"+str(stride)
        v,grids[name] = read(w,r,BASE*stride,contour)
        forecasts[name] = pairs(v)
    return dict(packet=i,abstained=False,fit=state,receipt=fit["receipt"],r=r,omega=omega,
                grids=grids,terms={k:pairs([v])[0] for k,v in terms.items()},forecasts=forecasts,
                products={str(p):product(w[:P.index(p)+1]) for p in PROBES})


def run(args):
    import json
    from band214 import HERE, path
    src = pins(*SRC)
    # Do not load the dense predictions, their root lists or any comparison data.
    def raw(file):
        return json.loads((HERE/path(file+".json")).read_bytes())
    early = raw("eleven")
    require(tuple(early["primes"])==P[:11],"Budget")
    jobs = [(i,x,v) for i,(x,v) in enumerate(zip(early["packets"],raw("extension")["rows"],strict=True))]
    contour = BoundedContour.build(1.50,1216)
    require(1<=args.workers<=4,"Workers")
    args.workers = min(3,args.workers)
    with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
            patch.multiple(shift.joint,LAST=shift.LAST,P=P),patch.object(shift.design,"LAST",shift.LAST):
        rows = blind_map(lambda j:predict(j,contour),jobs,args)
    sizes = sorted({v["grids"]["adaptive"]["n"] for v in rows if not v["abstained"]})
    print("Adaptive heights",sizes,"abstentions",[v["packet"] for v in rows if v["abstained"]],
          "faults",[v["packet"] for v in rows if not v["abstained"] and v["fit"]["faults"]])
    finish("sparse.json",src,args.write,rows=rows,points=pairs(S[1:]),primes=P,placement=shift.ARMS["108"],
           scope="Adaptive sparse wave and separate controls. The model fit uses eleven public weights and a shared search.")


if __name__=="__main__":
    run(options(__doc__))

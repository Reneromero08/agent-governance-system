"""Find candidate active rows of an optimal bounded-error measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from functools import cache
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from peel227 import need,digest,encoded,mode,save,lock
from transfer252 import support

# This analytical control does not read any archived level.
TARGETS = {13:(3,2),17:(4,1),29:(5,2),37:(6,1),41:(5,4),53:(7,2),61:(6,5)}
N = 1535


@cache
def ratios():
    atoms = {F(a*a+b*b,5) for a in range(2,18) for b in range(1,a)
             if 5<a*a+b*b<=320}
    s = {F(1)}
    while True:
        t = s|{u*v for u in s for v in atoms if u*v<=64}
        if t==s:
            break
        s = t
    need(len(t)==154 and np.array_equal(list(map(float,sorted(t))),support()),"Dictionary")
    return tuple(sorted(t))


def free(p):
    # Grant perfect S,Q,H. The nuisance space stays unrestricted elsewhere.
    a = tuple(t for t in ratios() if t not in (5,25,F(p,5)))
    need(len(a)==151 and p in a,"Missing line")
    return a


def propose(p):
    x = free(p)
    C = np.cos(np.outer(np.arange(N)/4,np.log(list(map(float,x)))))
    q,r = np.linalg.qr(C)
    j = x.index(p)
    v = np.linalg.solve(r.T,np.eye(len(x))[j])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*threads")
        fit = linprog(-v/np.linalg.norm(v),A_ub=np.vstack((q,-q)),b_ub=np.ones(2*N),
                      bounds=(None,None),method="highs-ds",
                      options=dict(threads=1,dual_feasibility_tolerance=1e-9,
                                   primal_feasibility_tolerance=1e-9))
    need(fit.success,fit.message)
    w = np.diff(fit.ineqlin.marginals.reshape(2,-1),axis=0).ravel()
    active = np.flatnonzero(w).tolist()
    need(len(active)==len(x),"Degenerate initial support")
    return active


if __name__=="__main__":
    s = {str(p):propose(p) for p in TARGETS}
    out = dict(active=s,ratios=[str(x) for x in ratios()],
               inputs={"design254.py":digest(Path(__file__).read_bytes()),
                       "curiosity251.py":digest(lock("curiosity251.py"))})
    save("design254.json",encoded(out),mode())
    print("Proposals only",list(s))

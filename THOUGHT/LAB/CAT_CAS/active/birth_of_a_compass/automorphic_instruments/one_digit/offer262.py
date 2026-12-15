"""Propose a coordinated perturbation and a dual witness by adding violated sensor constraints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh offer262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from warnings import catch_warnings,simplefilter
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from double261 import system,X,Y,angle,split,ball,E,H,N
from peel227 import need,mode,lock,digest,encoded,save

SRC = ("offer262.py","COHERENT262.md","double261.py","grade262.json","centroid262.json")
C = 10**9
D = 10**10


def basis():
    a,f,v,x,_ = system()
    anchor = angle((2,1),64)[1]/5
    at = {p:ball(2*angle(split()[p],64)[1]/anchor)*(-7*f[p]).exp() for p in x}
    keep = sorted(p for p,y in at.items() if abs(y)>0 and abs(x[p])+ball(E)/abs(y)<2)
    need(keep,"Empty search")
    return a,f,x,at,keep


def proposal():
    # Floating proposal only. No comparison against actual displaced
    # roots and no call to the interval or witness checker here.
    a,f,_,_,primes = basis()
    z = complex(float(X),float(Y))
    w = np.array([float(f[m]) for m in a])
    values = np.array([complex(v) for v in a.values()])
    p2 = (values*w**2).sum()/2
    p3 = -(values*w**3).sum()/6
    ell = np.array([float(f[m]) for m in primes])
    c = (np.exp((7-z)*ell)*(ell+p3/p2)/(2*p2)).real/C
    j = np.arange(N)*float(H)
    zero = np.exp(-(j[:,None]*1j+7-z)*w)@values
    mat = (np.exp(-1j*j[:,None]*ell)/zero[:,None]).real
    active = np.zeros(N,dtype=bool)
    rank = abs(mat@c)
    log = []
    for cycle in range(40):
        add = np.argsort(-rank,kind="stable")[:384 if not cycle else 128]
        active[add] = True
        idx = np.flatnonzero(active)
        part = mat[idx]
        with catch_warnings():
            simplefilter("ignore",OptimizeWarning)
            sol = linprog(-c,A_ub=np.vstack((part,-part)),b_ub=np.ones(2*len(idx)),
                          bounds=(-1,1),method="highs-ipm",options=dict(
                          threads=1,parallel=False,primal_feasibility_tolerance=1e-9,
                          dual_feasibility_tolerance=1e-9))
        need(sol.success,str(sol.message))
        rank = abs(mat@sol.x)
        missing = int(np.sum(rank>1+1e-8))
        log.append(dict(rows=len(idx),unmet=missing))
        print("Pass",cycle,len(idx),missing,flush=True)
        if not missing:
            break
        rank[active] = -1
    need(not missing,"Active set failed")
    alpha,beta = np.split(sol.ineqlin.marginals,2)
    dual = [[int(i),round(float(t)*D)] for i,t in zip(idx,beta-alpha,strict=True)
            if round(float(t)*D)]
    return dict(primes=primes,primal=[round(float(x)*D) for x in sol.x],
                dual=dual,progress=log,unit=D,coefficient=C,sites=N,
                screened=N*len(log),fraction="49999/50000")


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("offer262.json",encoded(dict(inputs=src,**proposal())),write)

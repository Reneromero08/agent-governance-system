"""Propose signed prices on a net of complex directions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rays262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from warnings import catch_warnings,simplefilter
from scipy.optimize import linprog,OptimizeWarning
from offer262 import basis,C,D
from double261 import X,Y,H,N
from grade254 import load
from peel227 import need,mode,lock,digest,encoded,save

SRC = ("FAN262.md","rays262.py","offer262.py","offer262.json",
       "coherent262.json","double261.py")


def price(mat,c):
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
        print(len(idx),end=" ",flush=True)
        if not missing:
            break
        rank[active] = -1
    need(not missing,"Active set failed")
    alpha,beta = np.split(sol.ineqlin.marginals,2)
    dual = [[int(i),round(float(t)*D)] for i,t in zip(idx,beta-alpha,strict=True)
            if round(float(t)*D)]
    print("complete",flush=True)
    return dict(dual=dual,progress=log)


def run():
    a,f,_,_,ps = basis()
    z = complex(float(X),float(Y))
    w = np.array([float(f[m]) for m in a])
    values = np.array([complex(v) for v in a.values()])
    p2 = (values*w**2).sum()/2
    p3 = -(values*w**3).sum()/6
    ell = np.array([float(f[m]) for m in ps])
    u = np.exp((7-z)*ell)/C
    mid = u*(ell+p3/p2)/(2*p2)
    j = np.arange(N)*float(H)
    zero = np.exp(-(j[:,None]*1j+7-z)*w)@values
    mat = (np.exp(-1j*j[:,None]*ell)/zero[:,None]).real
    old = load("offer262.json")
    quotes = [dict(dual=old["dual"],progress=old["progress"])]
    for v in [mid*np.exp(-1j*np.pi*k/8) for k in range(1,8)]+[u,-1j*u]:
        quotes.append(price(mat,v.real))
    return dict(primes=ps,quotes=quotes,unit=D,coefficient=C,sites=N)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("rays262.json",encoded(dict(inputs=src,**run())),write)

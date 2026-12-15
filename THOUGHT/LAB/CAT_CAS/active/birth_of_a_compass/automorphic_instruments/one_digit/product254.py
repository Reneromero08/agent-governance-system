"""Impose one exact prime-product relation on the capped norm-61 dictionary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh product254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from flint import arb,arb_mat,ctx

from design254 import free,TARGETS,N
from minimax254 import bounds,ball,dictionary,SCALE
from transfer252 import angle
from peel227 import lock,digest,encoded,save,mode,need

P,X,Y = 61,F(17,5),F(89,5)
Z = X*Y
KEYS = tuple(t for t in free(P) if t!=Z)


def products(ratio):
    # Enumerate every possible multiset in the formal logarithm.
    atoms = sorted({F(a*a+b*b,5) for a in range(2,18) for b in range(1,a)
                    if 5<a*a+b*b<=320})
    def walk(left,lower):
        if left==1:
            yield ()
        for i in range(lower,len(atoms)):
            if atoms[i]>left:
                break
            for tail in walk(left/atoms[i],i):
                yield (atoms[i],)+tail
    return list(walk(ratio,0))


def propose():
    C = np.cos(np.outer(np.arange(N)/4,np.log(list(map(float,KEYS)))))
    q,r = np.linalg.qr(C)
    v = np.linalg.solve(r.T,np.eye(len(KEYS))[KEYS.index(P)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*threads")
        out = linprog(-v/np.linalg.norm(v),A_ub=np.vstack((q,-q)),b_ub=np.ones(2*N),
                      bounds=(None,None),method="highs-ds",
                      options=dict(threads=1,dual_feasibility_tolerance=1e-9,
                                   primal_feasibility_tolerance=1e-9))
    need(out.success,out.message)
    return np.flatnonzero(np.diff(out.ineqlin.marginals.reshape(2,-1),axis=0)[0]).tolist()


def certify(active):
    need(products(X)==[(X,)] and products(Y)==[(Y,)] and products(Z)==[(X,Y)],"Log support")
    need(len(active)==len(set(active))==len(KEYS)==150,"Design")
    ctx.threads,ctx.prec = 1,192
    cols = dictionary()
    A = arb_mat([cols[t] for t in KEYS]).transpose()
    B = arb_mat([[A[k,i] for i in range(len(KEYS))] for k in active])
    inv = B.inv()
    j = KEYS.index(P)
    d = abs(ball(angle(TARGETS[P],64)[0]))
    limit = arb(3)/100
    # Lower bound. Normalize to the full grid, including ALL unsampled
    # sites. Products are equal on the two opposite parameter vectors.
    signs = [1 if inv[j,i]>0 else -1 for i in range(len(active))]
    v = inv*arb_mat([[s] for s in signs])
    values = A*v
    norm = max(abs(values[i,0]).upper() for i in range(N))
    safety = norm+arb("1e-27")
    need(all(abs(values[i,0])<safety for i in range(N)),"Raw collision")
    e = arb(95)/(10**7*2**25)
    amp = {t:e*ball(t)**2*v[i,0]/safety for i,t in enumerate(KEYS)}
    need(all(abs(a)<2 for t,a in amp.items() if t not in (1,P)),"Nuisance outside cap")
    shared = -amp[X]*amp[Y]
    need(abs(shared)<2,"Excluded common term")
    lower = abs(amp[P])/(2*d)
    need(lower>limit,"No obstruction at 25")

    # Upper bound. Invert on just these 150 sites ignoring Z at first.
    # Clip X,Y into [-2,2] then subtract the predicted product response.
    effect = inv*arb_mat([[cols[Z][i]/ball(Z)**2] for i in active])
    def measure(t):
        i = KEYS.index(t)
        return ((e/2)*ball(t)**2*sum(abs(inv[i,k]) for k in range(len(KEYS))),
                ball(t)**2*abs(effect[i,0]))
    ex,ey,g = map(measure,(X,Y,P))
    # |Z|<=2 initially. A product of two clipped values is 2-Lipschitz
    # in each argument. The terms share the same 150 readings.
    dx,dy = [a+2*b for a,b in (ex,ey)]
    correction = g[1]*2*(dx+dy)
    upper = (g[0]+correction)/(2*d)
    print("Lower",float(lower),"upper",float(upper),"product charges",float(dx),float(dy),
          "correction",float(correction),"uncorrected leakage",float(g[1]*2))
    need(upper<limit,"No guarantee at 26")
    return dict(active=active,signs=signs,normalization=bounds(safety),
                lower25=bounds(lower),upper26=bounds(upper),shared=bounds(shared),
                first_error=bounds(dx),second_error=bounds(dy),
                initial_sum_error=bounds(g[0]+2*g[1]),correction=bounds(correction),
                product=[str(X),str(Y),str(Z)])


if __name__=="__main__":
    wr = mode()
    proof = certify(propose())
    pins = {k:digest(lock(k)) for k in ("design254.py","minimax254.py","transfer252.py")}
    pins["product254.py"] = digest(Path(__file__).read_bytes())
    save("product254.json",encoded(dict(inputs=pins,proof=proof,scale=SCALE)),wr)

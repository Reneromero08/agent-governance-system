"""Propose a three-wave ambiguity using the unrestricted extreme triangle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh aim267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from attacks264 import lp
from shape267 import instrument
from grade254 import load,check
from peel227 import save,encoded,need,lock,digest,mode

SRC = tuple("""
TEST267.md aim267.py shape267.json shape267.py geom267.py device267.json
attacks264.py sites262.py joint266.py grade254.py peel227.py
""".split())
S = 10**12


def run():
    p = load("shape267.json")
    check(p["inputs"])
    t = p["reports"][0]
    need(t["contacts"]==3,"Acute model")
    m,ids,*_ = instrument(load("device267.json"))
    A = np.c_[np.array([m.mat[k] for k in ids]),np.ones(len(ids))]
    G = np.vstack([A,np.eye(140)[:-1]])
    Z = np.zeros_like(G)
    C = np.block([[G,Z],[Z,G],[G,-G]])
    points = np.array([[float(F(u)) for u in v] for v in t["triple"]])
    x = np.array([float(F(u)) for u in t["center"]])
    lam = np.linalg.solve(np.c_[points/10**6,np.ones(3)].T,np.r_[x/10**6,1.])
    need(lam.min()>0,"Barycentric weights")
    grad = (points-x)*lam[:,None]/10**6
    Q = np.array([[float(u) for u in m.f.price(k)] for k in (0,4)])
    cost = np.c_[grad[1:]@Q,np.zeros(2)].ravel()
    sol = lp(-cost,np.vstack([C,-C]),np.ones(2*len(C)),[(None,None)]*len(cost))
    need(sol.success,sol.message)
    d = np.rint(.999991*S*sol.x).astype(np.int64)
    need(abs(C@(d/S)).max()<.9999911,"Margins")
    u = np.vstack([np.zeros(140,dtype=np.int64),2*d.reshape(2,-1)])
    u[:,:-1] -= (u[:,:-1].max(0)+u[:,:-1].min(0))//2
    need(abs(u[:,:-1]).max()<=S,"Box")
    return dict(unit=S,ids=ids,worlds=u.tolist(),programs=1)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("aim267.json",encoded(dict(inputs=src,**run())),write)

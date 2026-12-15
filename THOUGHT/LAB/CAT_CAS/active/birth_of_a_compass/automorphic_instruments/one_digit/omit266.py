"""Seek single omissions with the existing half-difference recipe.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh omit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from pin266 import S
from joint266 import Family,kernel,objective
from attacks264 import maximize
from grade254 import check,load
from peel227 import save,mode,encoded,need,digest,lock
from flint import arb,acb
import numpy as np

SRC = tuple("""
OMIT266.md omit266.py pin266.py joint266.py pick266.json pin266.json
direct266.json attacks264.py prices264.py angle264.py grade254.py peel227.py
""".split())


def generate():
    p = load("pick266.json")
    check(p["inputs"])
    ids = p["ids"]
    need(ids==sorted(set(ids)) and len(ids)==92,"Dictionary")
    f = Family()
    f.extend(ids)
    A = np.c_[np.asarray([f.mat[j] for j in ids]),np.ones(len(ids))]
    c = np.array([float(x) for x in objective(f.f,3)])
    H = np.array([[complex(v) for v in row] for row in kernel(f.f)])
    M = np.real(complex(acb(0,-arb.pi()*3/256).exp())*H)
    cases = []
    for j in ids:
        ix = [i for i,k in enumerate(ids) if k!=j]
        sol = maximize(A,c,ix)
        w = np.rint(.999991*S*sol).astype(np.int64)
        need((abs(A[ix]@(w/S))<.9999911).all() and abs(w[:-1]).max()<=S,"Outside")
        mean = (S-abs(w[:-1]))*np.where(M@(w[:-1]/S)<0,-1,1)
        cases.append(dict(omit=j,half=w[:-1].tolist(),mean=mean.tolist(),gain=int(w[-1])))
    print("Frozen omissions",len(cases),flush=True)
    return dict(cases=cases,ids=ids,scale=S)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("omit266.json",encoded(dict(inputs=src,**generate())),write)

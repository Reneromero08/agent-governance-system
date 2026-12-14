"""Carry common spectral drift through the final cosine fit and intersect the references.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh correlate233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import numpy as np
from flint import ctx,arb,arb_mat
from scipy.linalg import lstsq
from even230 import Inversion
from grade230 import LEVELS,enclose
from grade233 import grade
from peel227 import HERE,need,encoded,mode,save,digest,lock

SRC = ("grade233.py","grade233.json","refine233.json","blind233.json",
       "instrument233.json","even230.py","grade230.py","peel227.py")


def tighten():
    # Only the final level has an open worst-perturbation comparison
    # after derivative projection. Keep the very same equations.
    s = Inversion(LEVELS[-1],22,21,(571,642))
    a,d,e = s.equations()
    n = len(s.modes)
    low = [j for j,(u,v) in enumerate(s.modes) if u*u+v*v<=9**2 and j]
    arr = np.array(a.tolist(),dtype=float)
    scale = np.linalg.norm(arr[:,1:],axis=0)
    rhs = np.eye(n)[low,1:]
    w,_,_,_ = lstsq((arr[:,1:]/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
    L = arb_mat(w.T.tolist())
    M,D = L*a,L*d
    C = arb_mat(np.abs(w.T).tolist())
    E = C*e
    tail = s.tail()
    def bound(j,col,x):
        zero = sum(abs(M[j,i]-int(i==col))*s.sizes[i] for i in range(1,n))
        # The same spectral shift multiplies every component.
        # Enclose D x first and only then take its absolute value.
        first = s.delta*abs(sum(D[j,i]*x[i] for i in range(n)))
        second = s.delta**2/(1-s.delta)*sum(E[j,i]*s.sizes[i] for i in range(n))
        rest = tail*sum(C[j,i] for i in range(C.ncols()))
        return -M[j,0]+arb(0,zero+first+second+rest)
    x = [arb(1)]+[arb(0,b) for b in s.sizes[1:]]
    rough = [bound(j,col,x) for j,col in enumerate(low)]
    for col,b in zip(low,rough,strict=True):
        if b.rad()<s.sizes[col]:
            x[col] = b
    d,m,v = [bound(low.index(k),k,x) for k in s.cols]
    need(1+v-m*m>0,"Branch split")
    h = (1+v-m*m).sqrt()
    return dict(low=[enclose(x[k]) for k in low],triple=list(map(enclose,[d,m+h,m-h])),
                gap=enclose(2*h))


def run(write):
    ctx.prec,ctx.threads = 144,1
    src = {f:digest((HERE/f).read_bytes()) for f in SRC}
    src["correlate233.py"] = digest((HERE/"correlate233.py").read_bytes())
    pred = json.loads(lock("blind233.json"))
    inst = json.loads(lock("instrument233.json"))
    refined = json.loads((HERE/"refine233.json").read_bytes())
    orig = json.loads((HERE/"grade233.json").read_bytes())
    record = tighten()
    def intersect(*pairs):
        a = max(x for x,y in pairs)
        b = min(y for x,y in pairs)
        need(a<=b,"Disjoint intervals")
        return [a,b]
    primary = []
    for k,(p,q) in enumerate(zip(orig["refs"]["primary"],refined["refs"]["primary"],strict=True)):
        v = {key:[intersect(x,y) for x,y in zip(p[key],q[key],strict=True)] for key in ("gaps","triple")}
        if k==5:
            v["gaps"][0] = intersect(v["gaps"][0],record["gap"])
            v["triple"] = [intersect(x,y) for x,y in zip(v["triple"],record["triple"],strict=True)]
        primary.append(v)
    conjugate = [dict(triple=[p["triple"][k] for k in (0,2,1)],
                      gaps=[[-b,-a] for a,b in p["gaps"]]) for p in primary]
    refs = dict(primary=primary,conjugate=conjugate)
    out = {name:grade(pred["groups"][name],r,inst) for name,r in refs.items()}
    print("Last gap",record["gap"])
    for name,score in out.items():
        print(name,score["alice"],[(r["clean"]["correct"],r["clean"]["open"],
              r["clean"]["wrong"],r["over"],r["pressure_over"]) for r in score["bob"]])
    save("correlate233.json",encoded(dict(inputs=src,unit=10**12,refs=refs,results=out,
                                         correction=record)),write)


if __name__=="__main__":
    run(mode())

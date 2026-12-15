"""Tighten the one limiting reference after grading, without reading the odd data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh refine252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
import json
import numpy as np
from flint import arb, arb_mat, ctx
from scipy.linalg import lstsq

from cosine252 import Grid, TARGETS, enclose, seeds
from peel227 import need, encoded, digest, save, lock, mode


class Tight(Grid):
    def radial(self,y):
        data = super().radial(y)
        for n,(v,d,_) in data.items():
            z = self.freq[n]*y
            t = (self.r/z).atan()
            b = z*t.cos()
            gauss = self.g*y*((self.delta-self.r)*t-b).exp()*(arb.pi()/(2*b)).sqrt()
            data[n] = v,d,gauss*(t*t+1/b)/2
        return data


def narrow():
    ctx.threads,ctx.prec = 1,192
    seed = seeds()[57]
    s = Tight(seed,31,32,(612,675))
    a,d,e = s.equations()
    n = len(s.modes)
    arr,der = [np.array(x.tolist(),dtype=float) for x in (a,d)]
    # Use the same independent cosine equations to localize the coefficients
    # that enter the r derivative. High modes retain the divisor bound.
    low = [i for i,(u,v) in enumerate(s.modes) if u*u+v*v<=11**2 and i]
    targets = [s.modes.index(t) for t in TARGETS]
    x = [arb(1)]+[arb(0,z) for z in s.sizes[1:]]
    def fit(idx,annihilate):
        design = arr[:,1:]
        if annihilate:
            design = np.column_stack((design,der@np.array([float(u.mid()) for u in x])))
        scale = np.linalg.norm(design,axis=0)
        rhs = np.eye(design.shape[1])[np.array(idx)-1]
        w,_,_,_ = lstsq((design/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
        L = arb_mat(w.T.tolist())
        C = arb_mat(abs(w.T).tolist())
        B,D,E = L*a,L*d,C*e
        boxes = []
        for j,col in enumerate(idx):
            zero = sum(abs(B[j,k]-int(k==col))*s.sizes[k] for k in range(1,n))
            drift = s.delta*abs(sum(D[j,k]*x[k] for k in range(n)))
            rest = s.delta**2*sum(E[j,k]*s.sizes[k] for k in range(n))
            tail = s.tail()*sum(C[j,k] for k in range(C.ncols()))
            boxes.append(-B[j,0]+arb(0,zero+drift+rest+tail))
        return boxes

    for i,ball in zip(low,fit(low,False),strict=True):
        x[i] = x[i].intersection(ball)
    obs = fit(targets,True)
    m,k,a1,b1,a2,b2 = obs
    need(1+k-m*m>0,"Anchor")
    A = (1+k-m*m).sqrt()
    gaps = [2*A,2*(b1-m*a1)/A,2*(b2-m*a2)/A]
    return dict(seed=seed,checks=s.tests,coefficients=list(map(enclose,obs)),
                gaps=list(map(enclose,gaps)),localized=len(low))


def run(write):
    r = narrow()
    base = json.loads(lock("later_cosine252.json"))["rows"][57-43]
    need(r["seed"]==base["seed"],"Level 57")
    for key in ("gaps","coefficients"):
        for (a,b),(c,d) in zip(r[key],base[key],strict=True):
            need(max(a,c)<=min(b,d),"Independent intervals disagree")
    print("Level 57",r["gaps"])
    r["inputs"] = {k:digest(lock(k)) for k in ("cosine252.py","later_cosine252.json")}
    r["inputs"]["refine252.py"] = digest(Path(__file__).read_bytes())
    save("refine252.json",encoded(r),write)


if __name__=="__main__":
    run(mode())

"""Check a lower-height inversion independently and retain every original reference box.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lower256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
from math import ceil,pi
from pathlib import Path
import numpy as np
from flint import arb,arb_mat,ctx
from scipy.linalg import lstsq

from refine252 import Tight
from grade230 import enclose
from cosine256 import MODES,seeds,BASE
from peel227 import lock,save,mode,encoded,digest,need


class Lower(Tight):
    # This changes only the verified height thresholds of Inversion.
    # 1/3<y<=Y<3. For real t use |Y K_it(2 pi w Y)| <=
    # sqrt(Y)/(2 sqrt(w)) exp(-2 pi w Y) via cosh v >= 1 + v^2/2.
    # The prefactor is <1 for w>=1, so the original geometric bound
    # (including both applications and the divisor majorant) holds.
    def equations(self):
        rows,drows,erows = [],[],[]
        for num in self.heights:
            y = arb(num)/1000
            orig = self.radial(y)
            cache = {}
            for i in range(self.q):
                for j in range(i+1):
                    x,z = arb(2*i+1)/(4*self.q),arb(2*j+1)/(4*self.q)
                    den = y*y+x*x+z*z
                    need(den<1 and y/den<3,"Inversion")
                    key = (2*i+1)**2+(2*j+1)**2
                    if key not in cache:
                        cache[key] = self.radial(y/den)
                    reflected = cache[key]
                    def basis(s):
                        return [(2*k*s).cos_pi() for k in range(self.m+1)]
                    u,v,o,p = map(basis,(x,z,-x/den,z/den))
                    row,drow,erow = [],[],[]
                    for a,b in self.modes:
                        mult = 2 if b==0 or a==b else 4
                        first = mult*(u[a]*v[b]+u[b]*v[a])
                        second = mult*(o[a]*p[b]+o[b]*p[a])
                        n = a*a+b*b
                        c,d,e = orig[n]
                        r,s,t = reflected[n]
                        row.append(first*c-second*r)
                        drow.append(first*d-second*s)
                        erow.append(abs(first)*e+abs(second)*t)
                    rows.append(row)
                    drows.append(drow)
                    erows.append(erow)
        return arb_mat(rows),arb_mat(drows),arb_mat(erows)

    def tail(self):
        # Shell j < |mu| <= j+1. |c_mu| <= tau(mu) <= 4|mu|.
        y = arb(min(self.heights))/1000
        m = self.m
        u = (-2*arb.pi()*y).exp()
        ratio = u*(m+2)/(m+1)*((2*arb(m)+5)/(2*m+3))**2
        need(y>arb(1)/3 and m>=16 and ratio<1,"Tail")
        return self.g*8*(m+1)*(2*m+3)**2*u**m/(1-ratio)


def grid(seed):
    r = float(seed)
    h = 367 if r<27 else 410
    m = ceil((pi*r/2+44)/(2*pi*h/1000))
    need(m>=18,"Product radius")
    return m,m+1,(h,674)


def solve(seed,shape=None,modes=MODES):
    ctx.threads,ctx.prec = 1,192
    parameters = shape or grid(seed)
    s = Lower(seed,*parameters)
    a,d,e = s.equations()
    n = len(s.modes)
    arr,der = [np.array(z.tolist(),dtype=float) for z in (a,d)]
    low = [i for i,(u,v) in enumerate(s.modes) if i and u*u+v*v<=121]
    target = [s.modes.index(t) for t in modes]
    x = [arb(1)]+[arb(0,k) for k in s.sizes[1:]]
    # The higher-order terms and the omitted tail depend on absolute
    # row weights. Sum their column majorants before fitting the rows.
    sizes = arb_mat([[k] for k in s.sizes])
    env = (e*sizes)*s.delta**2
    tail = s.tail()
    penalty = arb_mat([[env[i,0]+tail] for i in range(env.nrows())])

    def fit(idx,cancel):
        z = arr[:,1:]
        if cancel:
            v = np.asarray([float(t.mid()) for t in x])
            z = np.column_stack((z,der@v))
        scale = np.linalg.norm(z,axis=0)
        rhs = np.eye(z.shape[1])[np.asarray(idx)-1]
        w,_,_,_ = lstsq((z/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
        # Every proposed row is evaluated on the original Arb matrices.
        L = arb_mat(w.T.tolist())
        B,D,P = L*a,L*d,arb_mat(abs(w.T).tolist())*penalty
        out = []
        for j,col in enumerate(idx):
            leak = sum(abs(B[j,k]-int(k==col))*s.sizes[k] for k in range(1,n))
            drift = s.delta*abs(sum(D[j,k]*x[k] for k in range(n)))
            out.append(-B[j,0]+arb(0,leak+drift+P[j,0]))
        return out

    for i,box in zip(low,fit(low,False),strict=True):
        x[i] = x[i].intersection(box)
    vals = fit(target,True)
    m,k,u,t,v = vals
    need(1+k-m*m>0,"Unresolved norm-five scale at "+seed)
    h = (1+k-m*m).sqrt()
    # Cross-check: t=(a*x+b*y)/2, v=(a*y+b*x)/2,
    # m=(a+b)/2, u=(x+y)/2. Never sort x and y independently.
    need((t+v-2*m*u).contains(0),"Product-sum discrepancy")
    deviations = [(t-m*u)/h,(m*u-v)/h,(t-v)/(2*h)]
    raw = [[enclose(u+d),enclose(u-d)] for d in deviations]
    d = deviations[0].intersection(deviations[1]).intersection(deviations[2])
    # Intersect the integer boxes too, because Arb stores a rounded radius.
    pair = []
    for w in zip(*raw,[enclose(u+d),enclose(u-d)],strict=True):
        lo,hi = max(z[0] for z in w),min(z[1] for z in w)
        need(lo<=hi,"Product estimates disagree")
        pair.append([lo,hi])
    return dict(seed=seed,grid=parameters,checks=s.tests,anchor=enclose(2*h),
                coefficients=list(map(enclose,vals)),inputs_to_intersection=raw,weights=pair)


def run(write):
    src = {f:digest(lock(f)) for f in BASE+("cosine254.py","cosine256.py")}
    src["lower256.py"] = digest(Path(__file__).read_bytes())
    # The group is chosen by index before any odd prediction is scored.
    # The original group solves and their widths are preserved.
    table = []
    for i,seed in enumerate(seeds()[:16]):
        r = solve(seed)
        print(i,[b-a for a,b in r["weights"]],flush=True)
        table.append(dict(id=i,**r))
    save("lower256.json",encoded(dict(inputs=src,rows=table,precision=192,modes=MODES)),write)


if __name__=="__main__":
    run(mode())

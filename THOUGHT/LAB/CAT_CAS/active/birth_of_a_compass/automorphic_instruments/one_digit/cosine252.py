"""Check the new split-prime targets with independent even inversion in Arb.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from math import ceil, log, pi

import numpy as np
from flint import acb, acb_poly, arb, arb_mat, ctx
from scipy.linalg import lstsq

from even230 import Inversion
from grade230 import enclose
from peel227 import need, lock, digest, encoded, save
from sample242 import seeds

TARGETS = ((2,1),(4,3),(4,1),(7,6),(5,2),(9,8))
SRC = ("cosine252.py","grade230.py","even230.py","sample242.py",
       "scan239.json","levels240.json","levels241.json","levels242.json")


class Grid(Inversion):
    """Taylor enclosure for K_nu on many nearby positive arguments."""
    def __init__(self,*args):
        super().__init__(*args)
        self.nodes = {}
        self.tests = 0

    def bessel(self,z):
        j = round(log(float(z))/log(1.06))
        if j not in self.nodes:
            # Use a dyadic bin center and verify the actual gap in Arb.
            c = arb(float(1.06**j))
            nu = self.orders
            a = acb(c).bessel_k(nu)
            coeff = [a,nu*a/c-acb(c).bessel_k(nu+1)]
            for i in range(70):
                v = (c*c+nu*nu-i*i)*coeff[i]-c*(i+1)*(2*i+1)*coeff[i+1]
                if i:
                    v += 2*c*coeff[i-1]
                if i>=2:
                    v += coeff[i-2]
                coeff.append(v/(c*c*(i+1)*(i+2)))
            # DLMF 10.32.9 on |w-c|=c/2. Majorize the integral with
            # exp(-c/2-c*t^2/4+t) and integrate on the full real line.
            bound = (-c/2+1/c).exp()*(4*arb.pi()/c).sqrt()
            error = arb(0,bound*arb(16)**(-len(coeff))*16/15)
            self.nodes[j] = c,acb_poly(coeff),acb(error,error)
            test = True
        else:
            test = False
        c,poly,err = self.nodes[j]
        need(32*abs(z-c)<c,"Taylor bin width")
        result = poly(z-c)+err
        if test:
            need(result.overlaps(acb(z).bessel_k(self.orders)),"Bessel cross-check")
            self.tests += 1
        return result

    def radial(self,y):
        data = {}
        for n,f in self.freq.items():
            z = f*y
            t = (self.r/z).atan()
            b = z*t.cos()
            env = self.g*y*((1-self.r)*t-b+1/(2*b)).exp()*(arb.pi()/(2*b)).sqrt()
            v = self.bessel(z)*self.g*y
            rest = arb(0,env*self.h**2/(1-self.h**2))
            data[n] = v.real+rest,v.imag/self.h+rest,env
        return data


def invert(s,radius=0):
    # Float linear algebra proposes the witnesses. Verify their action
    # on every column, independent of rank or loss of precision in the fit.
    a,d,e = s.equations()
    n = len(s.modes)
    idx = [s.modes.index(t) for t in TARGETS]
    low = [k for k,(u,v) in enumerate(s.modes) if u*u+v*v<=radius*radius]
    arr = np.array(a.tolist(),dtype=float)[:,1:]
    if low:
        arr = np.column_stack((arr,np.array(d.tolist(),dtype=float)[:,low]))
    scale = np.linalg.norm(arr,axis=0)
    rhs = np.eye(arr.shape[1])[np.array(idx)-1]
    w,_,rank,_ = lstsq((arr/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
    L = arb_mat(w.T.tolist())
    C = arb_mat(abs(w.T).tolist())
    A,B,E = L*a,L*d,C*e
    rows = []
    for j,col in enumerate(idx):
        zero = sum(abs(A[j,k]-int(k==col))*s.sizes[k] for k in range(1,n))
        drift = s.delta*sum(abs(B[j,k])*s.sizes[k] for k in range(n))
        rest = s.delta**2/(1-s.delta)*sum(E[j,k]*s.sizes[k] for k in range(n))
        tail = s.tail()*sum(C[j,k] for k in range(C.ncols()))
        rows.append((-A[j,0],zero,drift,rest,tail))
    return rows,int(rank)


def shape(seed):
    r = float(seed)
    height = 572 if r<36 else 621
    m = ceil((pi*r/2+34)/(2*pi*height/1000))
    return m,m+1,(height,677)


def read(seed):
    m,q,h = shape(seed)
    grid = Grid(seed,m,q,h)
    rows,rank = invert(grid,0)
    obs = [v+arb(0,sum(parts)) for v,*parts in rows]
    z,k,s,t,u,v = obs
    need(1+k-z*z>0,"Anchor gap")
    A = (1+k-z*z).sqrt()
    gap = [2*A,2*(t-z*s)/A,2*(v-z*u)/A]
    return dict(seed=seed,shape=(m,q,h),checks=grid.tests,rank=rank,
                coefficients=list(map(enclose,obs)),gaps=list(map(enclose,gap)),
                errors=[[enclose(r)[1] for r in x[1:]] for x in rows])


def run(group,write):
    ctx.prec,ctx.threads = 192,1
    source = {k:digest(lock(k)) for k in SRC if k!="cosine252.py"}
    from pathlib import Path
    source["cosine252.py"] = digest(Path(__file__).read_bytes())
    lock("sealed252.json")  # require Git seal, never decode a forecast
    ids = range(0,43) if group=="earlier" else range(43,76)
    levels = seeds()
    rows = []
    for i in ids:
        row = read(levels[i])
        rows.append(row)
        print(i,[b-a for a,b in row["gaps"]],flush=True)
    save(group+"_cosine252.json",encoded(dict(targets=TARGETS,scale=10**12,inputs=source,
                                                precision=ctx.prec,rows=rows)),write)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--write",action="store_true")
    parser.add_argument("--group",choices=("earlier","later"))
    args = parser.parse_args()
    for group in ((args.group,) if args.group else ("earlier","later")):
        run(group,args.write)

"""Bound three coefficients from the independent even companion by one-inversion row witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh even230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

from functools import lru_cache
from math import isqrt

import numpy as np
from scipy.linalg import lstsq
from flint import arb,acb,arb_mat,ctx

from peel227 import need

TARGET = ((1,1),(2,1),(4,3))
DELTA = "1e-7"
TICK = 10**12


@lru_cache(None)
def count(a,b):
    # One representative per unit orbit of divisors, no factor table.
    n = isqrt(a*a+b*b)
    return sum(1 for x in range(1,n+1) for y in range(n+1)
               if (a*x+b*y)%(x*x+y*y)==0 and (b*x-a*y)%(x*x+y*y)==0)


class Inversion:
    """Even cosine basis, one inversion, no point from the odd producer."""
    def __init__(self,seed,m,q,heights):
        self.r,self.delta = arb(seed),arb(DELTA)
        self.g = (arb.pi()*self.r/2).exp()
        self.h = arb(2)**-46
        self.m,self.q = m,q
        self.heights = heights
        self.modes = [(a,b) for a in range(1,m+1) for b in range(a+1) if a*a+b*b<=m*m]
        self.freq = {n:2*arb.pi()*arb(n).sqrt() for n in {u*u+v*v for u,v in self.modes}}
        self.orders = acb(-self.h,self.r)
        self.cols = [self.modes.index(v) for v in TARGET]
        self.sizes = [count(*p) for p in self.modes]

    def radial(self,y):
        data = {}
        for n,f in self.freq.items():
            z = f*y
            # Cauchy bound on |u|<=1 via contour translation of K_i(r+u).
            t = (self.r/z).atan()
            b = z*t.cos()
            env = self.g*y*((1-self.r)*t-b+1/(2*b)).exp()*(arb.pi()/(2*b)).sqrt()
            v = acb(z).bessel_k(self.orders)*self.g*y
            # Real Taylor coefficients at r. Evaluate at r+i*h.
            rest = env*self.h**2/(1-self.h**2)
            value = v.real+arb(0,rest)
            derivative = v.imag/self.h+arb(0,rest)
            data[n] = value,derivative,env
        return data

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
                    need(den<1 and y/den<2,"Inversion")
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
        need(y>arb(1)/2 and m>=16 and ratio<1,"Tail")
        return self.g*8*(m+1)*(2*m+3)**2*u**m/(1-ratio)

    def certify(self):
        a,d,e = self.equations()
        n = len(self.modes)
        arr = np.array(a.tolist(),dtype=float)
        scale = np.linalg.norm(arr[:,1:],axis=0)
        target = np.eye(n)[self.cols,1:]
        w,_,rank,_ = lstsq((arr[:,1:]/scale).T,(target/scale).T,
                           cond=1e-13,lapack_driver="gelsy")
        need(rank==n-1,"Even rank")
        # Float rows are witnesses only. Verify their action on all columns in balls.
        L = arb_mat(w.T.tolist())
        q,v = L*a,L*d
        err = arb_mat([[abs(u) for u in row] for row in L.tolist()])*e
        out = []
        for j,index in enumerate(self.cols):
            zero = sum(abs(q[j,k]-int(k==index))*self.sizes[k] for k in range(1,n))
            slope = self.delta*sum(abs(v[j,k])*self.sizes[k] for k in range(n))
            high = self.delta**2/(1-self.delta)*sum(err[j,k]*self.sizes[k] for k in range(n))
            tail = self.tail()*sum(abs(L[j,i]) for i in range(L.ncols()))
            out.append((-q[j,0],zero,slope,high,tail))
        return out


def box(seed,m=22,q=21,heights=(571,642)):
    ctx.prec,ctx.threads = 144,1
    rows = Inversion(seed,m,q,heights).certify()
    d,s,v = [row[0]+arb(0,sum(row[1:])) for row in rows]
    sq = 1+v-s*s
    need(sq>0,"Cannot separate the conjugate branches")
    return rows,(d,s+sq.sqrt(),s-sq.sqrt())


if __name__=="__main__":
    from peel227 import mode
    need(not mode(),"Read-only pilot")
    _,v = box("17.45131992")
    need(all(x.rad()<arb("1e-5") for x in v),"Pilot bound")
    print([x.str(10) for x in v])

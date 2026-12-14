"""Build the two conjugate Hecke lifts from an odd Picard waveform without an Euler-product generator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh picard230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

from dataclasses import dataclass
from math import pi

import numpy as np
from flint import acb,arb,ctx
from scipy.fft import dct,dstn
from scipy.linalg import lstsq

from peel227 import need


SEEDS = ("17.45131992","20.70798880","22.96230105","23.88978413",
         "25.72392169","25.91864376","27.14498438")
TAU = 2*pi


class Bessel:
    """Piecewise polynomial table for exp(pi*r/2) K_ir, checked off the nodes."""
    def __init__(self,r,n=18):
        ctx.prec,ctx.threads = 128,1
        self.r = r
        self.scale = (arb.pi()*arb(float(r))/2).exp()
        self.order = acb(0,float(r))
        nodes = np.cos(pi*(np.arange(n)+.5)/n)
        knots = np.exp((np.arange(-32,40)[:,None]+.5+.5*nodes)/8)
        ys = self.ball(knots)
        coeff = dct(ys,type=2,axis=1)/n
        coeff[:,0] /= 2
        self.poly = np.array([np.pad(a,(0,n-len(a))) for a in
                              map(np.polynomial.chebyshev.cheb2poly,coeff)]).T.copy()

    def ball(self,x):
        return np.array([float(acb(float(t)).bessel_k(self.order).real*self.scale)
                         for t in np.ravel(x)]).reshape(np.shape(x))

    def __call__(self,x):
        need(np.min(x)>.01832,"Small argument")
        t = 8*np.log(np.minimum(x,120.))
        j = np.floor(t).astype(np.int32)
        d,i = 2*(t-j)-1,j+32
        u = self.poly[-1,i]
        for c in self.poly[-2::-1]:
            u = u*d+c[i]
        return np.where(x>120,0.,u)

    def error(self):
        x = np.exp(np.linspace(-3.91,4.78,223))
        return np.max(np.abs(self(x)-self.ball(x)))


def fold(z,height):
    z = z.copy()
    y = np.full(z.shape,height,dtype=float)
    for _ in range(40):
        z -= np.rint(z.real)+1j*np.rint(z.imag)
        d = z.real**2+z.imag**2+y*y
        mask = d<1-5e-15
        if not mask.any():
            need(y.min()>.70710677,"Outside domain")
            return z,y
        z[mask] = -z[mask].conj()/d[mask]
        y[mask] /= d[mask]
    raise ArithmeticError("Fold did not terminate")


def points(q):
    # Quarter torus, midpoint grid, only the upper triangle needs evaluating.
    i,j = np.triu_indices(q,1)
    return i,j,((i+.5)+1j*(j+.5))/(2*q)


@dataclass
class Odd:
    m: int
    k: Bessel
    coef: np.ndarray

    def __post_init__(self):
        self.u,self.v = np.array([(a,b) for a in range(2,self.m+1)
                              for b in range(1,a) if a*a+b*b<=self.m*self.m]).T
        self.freq = TAU*np.hypot(self.u,self.v)

    def basis(self,z):
        f = np.arange(self.m+1)*TAU
        a = np.sin(np.outer(z.real,f))
        b = np.sin(np.outer(z.imag,f))
        return 4*(a[:,self.u]*b[:,self.v]-a[:,self.v]*b[:,self.u])

    def at(self,z,y):
        out = np.empty(len(y))
        for j in range(0,len(y),1024):
            h = y[j:j+1024]
            out[j:j+len(h)] = (self.basis(z[j:j+len(h)])*self.k(np.outer(h,self.freq)))@self.coef*h
        return out

    def constraints(self,q,heights):
        # Fourier equations at different heights share the same coefficients.
        i,j,z = points(q)
        test = self.basis(z)/(4*q*q)
        equations = []
        for h in heights:
            p,t = fold(z,h)
            values = self.basis(p)*t[:,None]*self.k(np.outer(t,self.freq))
            equations.append(np.diag(h*self.k(self.freq*h))-test.T@values)
        return np.vstack(equations)

    def recover(self,q,h):
        i,j,z = points(q)
        w = np.zeros((q,q))
        p,y = fold(z,h)
        w[i,j] = self.at(p,y)
        w[j,i] = -w[i,j]
        # DST-II on both axes includes 2 per axis. The orbit sum has factor 4.
        return dstn(w,type=2)/(4*q*q)


def fit(a):
    scale = np.linalg.norm(a[:,1:],axis=0)
    x,_,rank,_ = lstsq(a[:,1:]/scale,-a[:,0],lapack_driver="gelsy",cond=1e-13)
    need(rank==len(scale),"Odd rank")
    return np.r_[1.,x/scale]


def solve(seed,m=17,q=44,heights=(.52,.61)):
    def matrix(r):
        w = Odd(m,Bessel(r),None)
        return w,w.constraints(q,heights)
    r = float(seed)
    w,a = matrix(r)
    x = fit(a)
    _,b = matrix(r+1e-6)
    v = (b-a)@x/1e-6
    dx = fit(np.column_stack((a@x,v,a[:,1:])))
    r += dx[1]
    need(abs(r-float(seed))<1e-7,"Spectral drift")
    w,a = matrix(r)
    w.coef = fit(a)
    res = np.linalg.norm(a@w.coef)/np.linalg.norm(a[:,0])
    extra = w.constraints(q+3,(.483,.653))
    check = np.linalg.norm(extra@w.coef)/np.linalg.norm(extra[:,0])
    return w,np.array([res,check,w.k.error()])


def extend(w,radius,q=None,ratios=(1.,.91)):
    # Estimate a_(a+ib) from folded spatial samples. Select by radial leverage.
    m = int(np.sqrt(5)*radius)+1
    q = q or 3*m
    a,b = np.tril_indices(m+1,-1)
    active = (b>0)&(a*a+b*b<=m*m)
    a,b = a[active],b[active]
    f = TAU*np.hypot(a,b)
    vals,weights = [],[]
    for scale in ratios:
        h = scale*w.k.r/(TAU*m)
        vals.append(w.recover(q,h)[a-1,b-1])
        weights.append(h*w.k(h*f))
    vals,weights = np.stack(vals),np.stack(weights)
    pick = np.abs(weights).argmax(axis=0)
    ii = pick,np.arange(len(a))
    need(np.min(abs(weights[ii]))>1e-8,"Radial leverage")
    tab = np.zeros((m+1,m+1))
    tab[a,b] = vals[ii]/weights[ii]
    tab[b,a] = -tab[a,b]
    scale = tab[2,1]
    need(abs(scale-1)<1e-6,"Odd normalization")
    return tab/scale


def odd(tab,u,v):
    return np.sign(u*v)*tab[np.abs(u),np.abs(v)]


def sum_rows(tab,radius,sites):
    # Recover the even part by the symmetrized translate of the odd wave.
    # All Gaussian integers in a disk, one per unit orbit. No primality tests.
    u,v = np.nonzero(np.fromfunction(lambda a,b:(a>0)&(a*a+b*b<=radius**2),
                                   (radius+1,radius+1),dtype=int))
    def trans(a,b):
        x,y = 2*a+b,2*b-a
        return odd(tab,2*a-b,a+2*b)+np.where((x%5==0)&(y%5==0),odd(tab,x//5,y//5),0.)
    even = (trans(u,v)+trans(u,-v))/2
    A2 = 1-odd(tab,10,5)+odd(tab,3,4)**2/4
    need(A2>1e-8,"Unresolved conjugate branches")
    asym = np.sqrt(A2)*odd(tab,u,v)
    z = u+1j*v
    t = np.asarray(sites)*pi/(30*np.log(5))
    M = np.exp(-12j*np.angle(z)-(6+1j*t[:,None])*np.log(abs(z)))
    E,B = M@even,M@asym
    return np.stack((E+B,E-B,B)),even,asym,z


if __name__=="__main__":
    from peel227 import mode
    need(not mode(),"Read-only pilot")
    wave,errors = solve(SEEDS[0])
    need(np.max(errors)<1e-10,"Pilot")
    print(SEEDS[0],wave.k.r,errors)

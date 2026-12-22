"""Study 305. Spatial reader adapted from measure290 and measure304.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
from pathlib import Path
from math import pi, isqrt, sqrt, ceil
import json
import numpy as np
import mpmath as mp
from scipy.fft import dct, dctn
from scipy.interpolate import PPoly
from scipy.linalg import lstsq

TAU = 2*pi


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


class Kernel:
    """Scaled K_ir via a shifted contour. Compare interpolation with mpmath."""
    def __init__(self,r):
        self.r = r
        n = 26
        nodes = np.cos(pi*(np.arange(n)+.5)/n)
        x = np.exp((np.arange(39)[:,None]+.5+.5*nodes)/8)
        # K_ir(x) = half the integral of exp(-x cosh(t) + irt) on R.
        # Shift by i(pi/2-delta) before quadrature to avoid cancellation.
        delta,step = .128,.009
        t = step*np.arange(801)
        weight = np.full(t.shape,step)
        weight[0] /= 2
        y = x[:,:,None]
        amplitude = np.exp(r*delta-y*np.sin(delta)*np.cosh(t))
        values = (amplitude*np.cos(r*t-y*np.cos(delta)*np.sinh(t)))@weight
        coeff = dct(values,type=2,axis=1)/n
        coeff[:,0] *= .5
        # cheb2poly drops trailing zero coefficients.
        self.poly = np.zeros((n,len(coeff)))
        for j,v in enumerate(coeff):
            a = np.polynomial.chebyshev.cheb2poly(v)
            self.poly[:len(a),j] = a
        with mp.workdps(48):
            scale = mp.exp(mp.pi*r/2)
            check_x = np.r_[np.exp((np.arange(39)+.5)/8),r]
            direct = np.array([float(mp.re(mp.besselk(mp.j*r,float(z)))*scale)
                               for z in check_x])
        self.error = float(np.max(np.abs(direct-self(check_x))))
        self.turn = direct[-1]

    def __call__(self,x):
        check(x.min()>1,"kernel domain")
        t = 8*np.log(np.minimum(x,120.))
        i = t.astype(np.int32)
        d = 2*(t-i)-1
        v = self.poly[-1,i]
        for c in self.poly[-2::-1]:
            v = v*d+c[i]
        return np.where(x>120.,0.,v)


def fold(x,y,h):
    x,y,z = x.copy(),y.copy(),np.full_like(x,h)
    for _ in range(40):
        x -= np.rint(x)
        y -= np.rint(y)
        den = x*x+y*y+z*z
        sel = den<1-5e-15
        if not np.any(sel):
            check(z.min()>.70710677,"domain")
            return x,y,z
        x[sel] /= -den[sel]
        y[sel] /= den[sel]
        z[sel] /= den[sel]
    raise ValueError("fold")


class Grid:
    def __init__(self,m,q):
        self.modes = [(a,b) for a in range(1,m+1) for b in range(a+1) if a*a+b*b<=m*m]
        self.a,self.b = np.array(self.modes).T
        self.freq = TAU*np.hypot(self.a,self.b)
        self.orbit = np.where((self.a==self.b)|(self.b==0),4.,8.)
        self.t = TAU*np.arange(m+1)
        i,j = np.tril_indices(q)
        self.x,self.y = (i+.5)/(2*q),(j+.5)/(2*q)
        self.basis = self.cosines(self.x,self.y)
        self.proj = (self.basis/self.orbit*np.where(i==j,1.,2.)[:,None]/q**2).T.copy()
        self.leak = float(np.max(abs(self.proj@self.basis-np.eye(len(self.modes)))))

    def cosines(self,x,y):
        a,b = np.cos(np.outer(x,self.t)),np.cos(np.outer(y,self.t))
        return (a[:,self.a]*b[:,self.b]+a[:,self.b]*b[:,self.a])*(self.orbit/2)

    def reflected(self,K,h):
        x,y,z = fold(self.x,self.y,h)
        return self.cosines(x,y)*K(np.outer(z,self.freq))*z[:,None]

    def solve(self,K,heights):
        rows = [np.diag(h*K(h*self.freq))-self.proj@self.reflected(K,h) for h in heights]
        A = np.vstack(rows)
        norm = np.linalg.norm(A[:,1:],axis=0)
        v,_,rank,_ = lstsq(A[:,1:]/norm,-A[:,0],cond=1e-13,lapack_driver="gelsy")
        check(rank==len(norm),"rank")
        u = np.r_[1.,v/norm]
        return u,float(np.linalg.norm(A@u)/np.linalg.norm(A[:,0]))


class Projector:
    def __init__(self,second,N):
        self.second=second
        self.N=N
        m=30 if second else 28
        n=max(71 if second else 64,ceil((2 if second else 1.75)*sqrt(N))+3)
        self.modes=[(a,b) for a in range(1,isqrt(N)+1) for b in range(a+1) if a*a+b*b==N]
        self.n=n
        i,j=self.i,self.j=np.tril_indices(n)
        t=(np.arange(n)+.5)/(2*n)
        self.x,self.y=t[i],t[j]
        modes=np.array(self.modes)
        check(len(modes)>0 and modes.max()<n,"shell")
        self.a,self.b=modes.T
        def basis(x,y):
            return np.cos(2*pi*x[:,None]*self.a)*np.cos(2*pi*y[:,None]*self.b)
        a,b=basis(self.x,self.y),basis(self.y,self.x)
        self.w=(a+(i!=j)[:,None]*b).T/n**2
        scale=np.where((self.a==self.b)|(self.b==0),2.,4.)
        gram=np.array([self.read(v) for v in (scale*(a+b)).T])
        self.gram=float(np.max(np.abs(gram-np.eye(len(modes)))))
        self.blank=None
        if min(self.a)>m:
            low=np.cos(2*pi*np.outer(t,np.arange(m+1)))
            v=low.sum(axis=1)
            self.blank=float(np.max(np.abs(self.read(v[i]*v[j]))))
            check(self.blank<1e-9,"no fold")
        check(self.gram<1e-9,"basis test")

    def read(self,v):
        if not self.second:
            return self.w@v
        u=np.zeros((self.n,self.n))
        u[self.i,self.j]=v
        u[self.j,self.i]=v
        return dctn(u,type=2,norm="backward",workers=1)[self.a,self.b]/(4*self.n**2)

    def acquire(self,r,k,g,c):
        N=self.N
        z=(r-2*self.second)/(2*pi*sqrt(N))
        radial=float(z*k(np.array([2*pi*z*sqrt(N)]))[0])
        check(abs(radial)>1e-6,"radial")
        u,v,y=fold(self.x,self.y,z)
        # Evaluate the same 26-term piecewise polynomials in compiled Horner form.
        # Kernel uses d=2*(8 log x - i) - 1 on piece i.
        # PPoly chooses a piece at its left endpoint. Encode the right and
        # left halves of each original piece separately, both starting at
        # |d|=0 at the center. This preserves floor(t), even for d<0.
        powers=np.arange(len(k.poly))[::-1]
        coefficients=np.repeat(k.poly[::-1],2,axis=1)
        coefficients[:,1::2]*=(-1.)**powers[:,None]
        pp=PPoly(coefficients,np.arange(coefficients.shape[1]+1))
        def fast(x):
            t=8*np.log(np.minimum(x,120.))
            i=np.floor(t)
            d=2*(t-i)-1
            slot=2*i+(d<0)
            return pp(np.minimum(slot+abs(d),np.nextafter(slot+1,slot)))
        test=np.geomspace(1.01,130.,5001)
        discrepancy=float(np.max(abs(fast(test)-k(test))))
        field=np.empty_like(y)
        for start in range(0,len(y),512):
            sl=slice(start,start+512)
            x=np.outer(y[sl],g.freq)
            vals=fast(x)
            discrepancy=max(discrepancy,float(np.max(abs(vals[0]-k(x[0])))))
            field[sl]=y[sl]*((g.cosines(u[sl],v[sl])*vals)@c)
        values=self.read(field)/radial
        check(discrepancy<1e-9,"radial implementation")
        return dict(norm=N,h=z,radial=radial,fast=discrepancy,coeff=values.tolist())

    def meta(self):
        return dict(norm=self.N,modes=self.modes,q=self.n,points=len(self.x),
                    basis=self.gram,blank=self.blank)


def run(high):
    rows=json.loads(Path("../picard_four303/centers303.json").read_bytes())
    norms=[2197,28561] if high else [13,169]
    check(norms==sorted(set(norms)) and all(1<n<=221**2 for n in norms),"request")
    grids=[Grid(28,53),Grid(30,58)]
    sensors=[[Projector(second,n) for n in norms] for second in (False,True)]
    out=[]
    for pair in rows:
        fits=[]
        for j,(r,g) in enumerate(zip(pair,grids,strict=True)):
            k=Kernel(r)
            h=r/(36*pi)
            c,res=g.solve(k,(.97*h,1.07*h,.66) if j else (h,1.11*h,.63))
            check(res<1e-6 and k.error<1e-7,"fit")
            readings=[s.acquire(r,k,g,c) for s in sensors[j]]
            fits.append(dict(r=r,res=float(res),kernel=float(k.error),readings=readings))
        out.append(fits)
        print("projected",len(out),flush=True)
    return dict(rows=out,grids=[[s.meta() for s in row] for row in sensors])

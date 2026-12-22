"""Project one unseen Fourier shell from low spatial modes, before angular aggregation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models
"""
from pathlib import Path
from math import pi,isqrt,sqrt
import json
import numpy as np
from scipy.fft import dctn
from scipy.interpolate import PPoly
from measure290 import Grid,fold,Kernel,ctx,check

N=32045
ADDRESSES=[(a,b) for a in range(1,isqrt(N)+1) for b in range(1,a) if a*a+b*b==N]


class Projector:
    def __init__(self,second):
        self.second=second
        m,q,n=(30,58,361) if second else (28,53,317)
        self.g=Grid(m,q)
        self.n=n
        i,j=self.i,self.j=np.tril_indices(n)
        t=(np.arange(n)+.5)/(2*n)
        self.x,self.y=t[i],t[j]
        modes=np.array(ADDRESSES)
        check(modes.shape==(8,2) and modes.max()<n and modes.min(axis=1).max()<n,"shell")
        self.a,self.b=modes.T
        def basis(x,y):
            return np.cos(2*pi*x[:,None]*self.a)*np.cos(2*pi*y[:,None]*self.b)
        a,b=basis(self.x,self.y),basis(self.y,self.x)
        self.w=(a+(i!=j)[:,None]*b).T/n**2
        gram=np.array([self.read(v) for v in (4*(a+b)).T])
        self.gram=float(np.max(np.abs(gram-np.eye(8))))
        # No folded images: each retained cosine factor is orthogonal
        # to the larger index of every target. Also check a dense low input.
        low=np.cos(2*pi*np.outer(t,np.arange(m+1)))
        high=np.cos(2*pi*np.outer(t,self.a))
        self.leak=float(np.max(np.abs(low.T@high/n)))
        v=low.sum(axis=1)
        self.blank=float(np.max(np.abs(self.read(v[i]*v[j]))))
        check(max(self.gram,self.leak,self.blank)<1e-9,"basis test")

    def read(self,v):
        if not self.second:
            return self.w@v
        u=np.zeros((self.n,self.n))
        u[self.i,self.j]=v
        u[self.j,self.i]=v
        return dctn(u,type=2,norm="backward",workers=1)[self.a,self.b]/(4*self.n**2)

    def acquire(self,r):
        k=Kernel(r)
        h=r/(36*pi)
        g=self.g
        c,res=g.solve(k,(.97*h,1.07*h,.66) if self.second else (h,1.11*h,.63))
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
        return dict(r=r,h=z,radial=radial,residual=float(res),kernel=float(k.error),
                    fast=discrepancy,coeff=values.tolist())

    def meta(self):
        return dict(grid=self.n,low=len(self.g.modes),gram=self.gram,leak=self.leak,
                    blank=self.blank,points=len(self.x))


def run():
    ctx.prec,ctx.threads=448,1
    rows=json.loads(Path("centers303.json").read_bytes())
    grids=[Projector(False),Projector(True)]
    out=[]
    for pair in rows:
        out.append([g.acquire(r) for g,r in zip(grids,pair,strict=True)])
        print("projected",len(out),flush=True)
    return dict(norm=N,addresses=ADDRESSES,grids=[g.meta() for g in grids],rows=out)

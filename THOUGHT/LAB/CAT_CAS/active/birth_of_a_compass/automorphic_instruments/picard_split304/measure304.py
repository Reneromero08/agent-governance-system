"""Read requested Fourier shells using only locations and spatial inversion.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer
"""
from pathlib import Path
from math import pi,isqrt,sqrt,ceil
import json
import numpy as np
from scipy.fft import dctn
from scipy.interpolate import PPoly
from measure290 import Grid,fold,Kernel,ctx,check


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


def run():
    ctx.prec,ctx.threads=448,1
    rows=json.loads(Path("../picard_four303/centers303.json").read_bytes())
    norms=json.loads(Path("request304.json").read_bytes())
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

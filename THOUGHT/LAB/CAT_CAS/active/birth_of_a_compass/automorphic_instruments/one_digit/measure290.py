"""Measure the same spectral locations with a new calibrated digital reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh measure290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization
"""
from pathlib import Path
from math import pi,ceil,floor
import json

import numpy as np
from scipy.fft import dct
from scipy.linalg import lstsq
from flint import ctx,acb,arb
from design282 import check, pin, save

SEEDS = ["scan239.json","levels240.json","levels241.json","levels242.json"]
PRIMES = ((2,1),(3,2),(4,1))
ACTIONS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
SCALE = 10**12
ADC = 4096
GUARD = 1e-7
TAU = 2*pi


def targets():
    out = list(PRIMES)
    for i,j in ACTIONS:
        x,y = PRIMES[i]
        u,v = PRIMES[j]
        for t in (v,-v):
            out.append(tuple(sorted((abs(x*u-y*t),abs(x*t+y*u)),reverse=True)))
    check(len(set(out))==15,"mode collision")
    return out


def locations():
    rows = []
    for f in SEEDS:
        source = json.loads(Path(f).read_bytes())["levels" if f==SEEDS[0] else "test"]
        rows.extend((v["seed"],v["refined"]) for v in source)
    check(len(rows)==len(set(rows))==76 and rows==sorted(rows),"levels")
    return rows


class Kernel:
    """Scaled K_ir via a shifted contour. Compare interpolation with Arb."""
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
        scale = (arb.pi()*arb(r)/2).exp()
        check_x = np.r_[np.exp((np.arange(39)+.5)/8),r]
        direct = np.array([float(acb(float(z)).bessel_k(acb(0,r)).real*scale)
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
        self.index = [self.modes.index(z) for z in targets()]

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


def acquire(K,g,v,s):
    h = K.r/(36*pi)
    u,res = g.solve(K,(h,1.11*h,.63))
    w,alt = v.solve(K,(.97*h,1.07*h,.66))
    result = []
    for i,j,k in zip(g.index,v.index,s.index,strict=True):
        y = K.r/s.freq[k]
        filt = s.proj[k]
        pilot = s.basis[:,k]*(y*K.turn)
        gain = float(filt@pilot)
        check(gain>0 and abs(gain-y*K.turn)<1e-11,"standard")
        weight = filt/gain
        check(float(weight@np.rint(np.zeros_like(pilot)*ADC))==0,"zero")
        # The field is continuous until digitization. Project a folded spatial
        # sample, never the coefficient in the fit used to produce that field.
        field = s.reflected(K,y)@u
        level = float(weight@field)
        digit = float(weight@np.rint(field*ADC)/ADC)
        fee = float(np.sum(abs(weight)))/(2*ADC)
        drift = max(abs(level-u[i]),abs(level-w[j]),abs(u[i]-w[j]))
        check(abs(level-digit)<=fee+1e-12,"ADC bound")
        lo,hi = floor((digit-fee-GUARD)*SCALE),ceil((digit+fee+GUARD)*SCALE)
        ok = drift<=GUARD and all(lo<=x*SCALE<=hi for x in [level,u[i],w[j]])
        result.append(dict(box=[lo,hi],gain=round(gain,13),fee=ceil(fee*SCALE),
                     drift=ceil(drift*SCALE),analog=round(level*SCALE),
                     digit=round(digit*SCALE),control=round(w[j]*SCALE),ok=bool(ok)))
    return result,[ceil(t*SCALE) for t in (K.error,res,alt)]


def run():
    ctx.prec,ctx.threads = 448,1
    files = SEEDS+["PLAN290.md","measure290.py","design282.py"]
    pins = {f:pin(f) for f in files}
    check(pins["PLAN290.md"]=="5aea461cc1d8d53b312d3d5fb4d73f2d13a9475497e8ed9970777d64f4ce67cd","plan")
    g,v,s = Grid(24,44),Grid(26,51),Grid(24,32)
    leak = max(z.leak for z in (g,v,s))
    check(leak<1e-11,"pilot leakage")
    rows = []
    for i,(seed,r) in enumerate(locations()):
        channels,errors = acquire(Kernel(float(r)),g,v,s)
        ok = all(t["ok"] for t in channels) and max(errors)<=GUARD*SCALE
        rows.append(dict(id=i,seed=seed,location=r,channels=channels,errors=errors,ok=ok))
        if i%10==0 or not ok:
            print(i,ok,errors,max(z["drift"] for z in channels),flush=True)
    check(pins=={f:pin(f) for f in files},"changed sources")
    return dict(scale=SCALE,adc=ADC,guard=GUARD,leak=ceil(leak*SCALE),inputs=pins,
                modes=targets(),rows=rows,passed=sum(r["ok"] for r in rows))


if __name__=="__main__":
    data = run()
    save("spatial290.json",data)
    print("calibrated",data["passed"],pin("spatial290.json"))

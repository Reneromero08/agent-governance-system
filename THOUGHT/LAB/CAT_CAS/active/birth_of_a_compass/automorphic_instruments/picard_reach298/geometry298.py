"""Fourier geometry on a simultaneous mask of split primes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py plan --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

import sys
from pathlib import Path
from math import isqrt,pi
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from measure290 import Kernel,ctx,fold
from design282 import check,pin

LO,HI = 60.30,62.30
SCAN = (26,54)
FITS = [(27,60),(29,66)]
FIT_H = (.52,.575,.61)
READ_H = (.493,.547,.637)
NODES = np.cos((np.arange(16)+.5)*pi/16)
NORMS = (29,101,137,149,173,197,229,257,293,337,373,401,449,509,541)
PARITIES = ("odd","even")


def select():
    pairs = {a*a+b*b:(a,b) for a in range(2,26) for b in range(1,a)}
    primes = sorted(n for n in pairs if all(n%i for i in range(2,isqrt(n)+1)))
    check(tuple(next(n for n in primes if n>=k*k) for k in (5,*range(10,24)))==NORMS,"panel")
    return [pairs[n] for n in NORMS]


TARGETS = select()


def kernel(r):
    ctx.prec,ctx.threads = 448,1
    return Kernel(float(r))


def bank():
    return [kernel(61.30+1.01*t) for t in NODES]


def addresses(m,parity):
    d = int(parity=="odd")
    free,hidden = [],[]
    for a in range(1+d,m+1):
        for b in range(d,a+1-d):
            n = a*a+b*b
            if n<=m*m:
                bad = any(n%p==0 for p in NORMS)
                check(bad==any((u*a+s*v*b)%p==0 and (u*b-s*v*a)%p==0
                      for p,(u,v) in zip(NORMS,TARGETS,strict=True) for s in (-1,1)),"support")
                (hidden if bad else free).append((a,b))
    check(all(t in hidden for t in TARGETS),"omission")
    return free,hidden


def shape(coords,x,y,parity):
    a,b = np.array(coords).T
    f = 2*pi*np.arange(1+max(a))
    freq = 2*pi*np.hypot(a,b)
    if parity=="odd":
        v,w = np.sin(np.outer(x,f)),np.sin(np.outer(y,f))
        return 4*(v[:,a]*w[:,b]-v[:,b]*w[:,a]),freq
    v,w = np.cos(np.outer(x,f)),np.cos(np.outer(y,f))
    scale = np.where((a==b)|(b==0),2.,4.)
    return scale*(v[:,a]*w[:,b]+v[:,b]*w[:,a]),freq


class Panel:
    def __init__(self,m,q,h,parity):
        self.parity = parity
        self.free,self.hidden = addresses(m,parity)
        i,j = np.triu_indices(q,int(parity=="odd"))
        x,y = (i+.5)/(2*q),(j+.5)/(2*q)
        B,self.freq = shape(self.free,x,y,parity)
        if parity=="odd":
            self.test = B.T/(4*q*q)
        else:
            a,b = np.array(self.free).T
            orbit = np.where((a==b)|(b==0),4.,8.)
            self.test = (B/orbit*np.where(i==j,1.,2.)[:,None]/q**2).T
        check(np.max(abs(self.test@B-np.eye(len(self.free))))<1e-11,"normalization")
        check(np.max(abs(self.test@shape(self.hidden,x,y,parity)[0]))<1e-11,"direct leak")
        self.h = h
        u,v,t = fold(x,y,h)
        b,f = shape(self.hidden,u,v,parity)
        self.omitted = (t[:,None]*b,np.outer(t,f))
        self.xyz = u,v,t

    def H(self,k):
        b,z = self.omitted
        return self.test@(b*k(z))

    def A(self,k):
        u,v,t = self.xyz
        b,f = shape(self.free,u,v,self.parity)
        return np.diag(self.h*k(self.h*f))-self.test@((b*t[:,None])*k(np.outer(t,f)))

    def freeze(self,knots):
        basis = np.column_stack([self.H(k) for k in knots])
        U,s,_ = np.linalg.svd(basis,full_matrices=True)
        self.mask = U[:,sum(s>1e-11):].T.copy()

    def leak(self,k):
        return float(np.max(abs(self.mask@self.H(k))))


def frozen(m,q,parity,knots):
    rows = [Panel(m,q,h,parity) for h in FIT_H]
    for b in rows:
        b.freeze(knots)
    check(sum(len(b.mask) for b in rows)>len(rows[0].free),"insufficient equations")
    return rows


def fresh(m,q,parity):
    return [Panel(m,q+3,h,parity) for h in READ_H]


def reverse(v):
    return v.reshape((3,-1)+v.shape[1:])[:,::-1].reshape(v.shape)


def dual(rows,k):
    H = np.vstack([b.H(k) for b in rows])
    idx = [rows[0].hidden.index(t) for t in TARGETS]
    s = np.eye(H.shape[1])[idx]
    U,sigma,V = np.linalg.svd(H,full_matrices=False)
    n = sum(sigma>1e-10)
    D = ((s@V[:n].T)/sigma[:n])@U[:,:n].T
    err = np.max(abs(D@H-s),axis=1)
    gain = np.linalg.norm(D,axis=1)
    live = abs(np.diag((D@reverse(H))[:,idx])-1)
    column = np.linalg.norm(H[:,idx],axis=0)
    return D,dict(error=err.tolist(),gain=gain.tolist(),live=live.tolist(),
                  column=column.tolist(),rank=int(n))

"""Before any spectral objective, test a fixed quotient and a live reversal.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh geometry297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

from pathlib import Path
from math import pi
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"one_digit"))
from measure290 import Kernel, ctx, fold
from design282 import check, save, pin

LO,HI = 58.25,60.25
SCAN = (26,54)
FITS = [(27,60),(29,66)]
FIT_H = (.52,.575,.61)
READ_H = (.493,.547,.637)
NODES = np.cos((np.arange(16)+.5)*pi/16)
TARGETS = [(5,2),(9,8),(12,1)]
SIGNS = [1,-1,-1]  # p, pa=8+9i, p*conj(a)=12-i


def kernel(r):
    ctx.prec,ctx.threads = 448,1
    return Kernel(float(r))


def addresses(m,hidden):
    return [(a,b) for a in range(2,m+1) for b in range(1,a)
            if a*a+b*b<=m*m and ((a*a+b*b)%29==0)==hidden]


def shape(coords,x,y):
    a,b = np.array(coords).T
    f = 2*pi*np.arange(1+max(a))
    v,w = np.sin(np.outer(x,f)),np.sin(np.outer(y,f))
    B = 4*(v[:,a]*w[:,b]-v[:,b]*w[:,a])
    return B,2*pi*np.hypot(a,b)


class Panel:
    """No hidden coefficients or forbidden test rows exist in this interface."""
    def __init__(self,m,q,h):
        self.free = addresses(m,False)
        self.hidden = addresses(m,True)
        check(self.free[0]==(2,1) and not set(self.free)&set(self.hidden),"support")
        for a,b in self.free+self.hidden:
            forbidden = any((5*a+s*2*b)%29==0 and (5*b-s*2*a)%29==0 for s in (-1,1))
            check(forbidden==( (a,b) in self.hidden ),"Gaussian divisibility")
        i,j = np.triu_indices(q,1)
        x,y = (i+.5)/(2*q),(j+.5)/(2*q)
        B,self.freq = shape(self.free,x,y)
        self.test = B.T/(4*q*q)
        self.h = h
        u,v,t = fold(x,y,h)
        b,f = shape(self.hidden,u,v)
        self.omitted = (t[:,None]*b,np.outer(t,f))
        self.xyz = u,v,t
        self.mask = None

    def H(self,k):
        b,z = self.omitted
        return self.test@(b*k(z))

    def A(self,k):
        u,v,t = self.xyz
        b,f = shape(self.free,u,v)
        return np.diag(self.h*k(self.h*f))-self.test@((b*t[:,None])*k(np.outer(t,f)))

    def freeze(self,bank):
        basis = np.column_stack([self.H(k) for k in bank])
        U,s,_ = np.linalg.svd(basis,full_matrices=True)
        self.mask = U[:,sum(s>1e-11):].T.copy()

    def leak(self,k):
        return float(np.max(abs(self.mask@self.H(k))))


def frozen(m,q,bank):
    rows = [Panel(m,q,h) for h in FIT_H]
    for b in rows:
        b.freeze(bank)
    check(sum(len(b.mask) for b in rows)>len(rows[0].free),"insufficient equations")
    return rows


def fresh(m,q):
    return [Panel(m,q+3,h) for h in READ_H]


def reverse(v):
    return v.reshape((3,-1)+v.shape[1:])[:,::-1].reshape(v.shape)


def dual(rows,k):
    H = np.vstack([b.H(k) for b in rows])
    idx = [rows[0].hidden.index(t) for t in TARGETS]
    s = np.eye(H.shape[1])[idx]*np.array(SIGNS)[:,None]
    U,sigma,V = np.linalg.svd(H,full_matrices=False)
    n = sum(sigma>1e-10)
    D = ((s@V[:n].T)/sigma[:n])@U[:,:n].T
    err = float(np.max(abs(D@H-s)))
    gain = float(max(np.linalg.norm(D,axis=1)))
    live = float(min(abs(np.diag((D@reverse(H))[:,idx])-SIGNS)))
    check(err<1e-6 and gain<1e4 and live>.1,"dual preflight "+str((err,gain,live)))
    return D,dict(error=err,gain=gain,live=live,rank=int(n))


def bank():
    return [kernel(59.25+1.01*t) for t in NODES]


def run():
    knots = bank()
    probes = [kernel(r) for r in np.linspace(LO,HI,9)]
    result = []
    for m,q in [SCAN]+FITS:
        blocks = frozen(m,q,knots)
        leak = max(b.leak(k) for k in probes for b in blocks)
        check(leak<1e-8,"coupling")
        test = fresh(m,q)
        gauges = [dual(test,k)[1] for k in probes]
        result.append(dict(radius=m,grid=q,hidden=blocks[0].hidden,
                   width=len(blocks[0].free),rows=[len(b.mask) for b in blocks],
                   leak=leak,gauges=gauges))
        print(m,result[-1]["width"],result[-1]["rows"],leak,
              max(v["gain"] for v in gauges),min(v["live"] for v in gauges),flush=True)
    save("geometry297.json",dict(inputs={x:pin(x) for x in [
        "geometry297.py","PLAN297.md","../one_digit/measure290.py","../one_digit/design282.py"]},
        designs=result))


if __name__=="__main__":
    run()

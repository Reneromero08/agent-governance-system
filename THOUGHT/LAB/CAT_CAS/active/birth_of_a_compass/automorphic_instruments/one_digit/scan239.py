"""Locate candidate G levels from small residuals of two folded sine systems.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh scan239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from math import pi
import numpy as np
from scipy.optimize import minimize_scalar

from bound235 import pins
from peel227 import need,mode,encoded,save
from picard230 import Odd,points,fold,fit,SEEDS,solve

GRID = (25,37)
CUT = 27.2
STEP = .04
HEIGHTS = (.52,.61)


class Scan:
    """Cache the Fourier kernel before varying the spectral parameter."""
    def __init__(self,m=16,q=34,angle=1.29,h=.028):
        w = Odd(m,None,None)
        _,_,z = points(q)
        basis = w.basis(z)/(4*q*q)
        self.u = (np.arange(int(5/h))+.5)*h
        self.offset = pi/2-angle
        # K_ir(x) = integral over t>=0 of exp(-x cosh t) cos(rt).
        # Shift the full even integral to t+i*angle and take half.
        def system(b):
            blocks = []
            for y,p,t in data:
                values = p*np.exp(-b*np.outer(t,w.freq))
                blocks.append(np.diag(y*np.exp(-b*y*w.freq))-basis.T@values)
            return np.vstack(blocks)
        data = []
        for y in HEIGHTS:
            p,t = fold(z,y)
            data.append((y,w.basis(p)*t[:,None],t))
        self.kernel = h*np.stack([system(b) for b in np.cosh(self.u+1j*angle)])
        self.shape = self.kernel.shape[1:]
        self.kernel = self.kernel.reshape(len(self.u),-1)

    def matrix(self,r):
        v = np.exp(r*(self.offset+1j*self.u))
        return (v@self.kernel).real.reshape(self.shape)

    def score(self,r):
        a = self.matrix(r)
        return np.linalg.norm(a@fit(a))/np.linalg.norm(a[:,0])

    def locate(self):
        grid = np.linspace(*GRID,1+round((GRID[1]-GRID[0])/STEP))
        y = list(map(self.score,grid))
        for j in range(1,len(grid)-1):
            a,b,c = grid[j-1:j+2]
            if not y[j]<min(y[j-1],y[j+1]):
                continue
            opt = minimize_scalar(lambda r:self.score(r)**2,bracket=(a,b,c),
                                  method="brent",tol=1e-12)
            need(opt.success,"No minimum")
            if opt.fun<1e-10:
                yield format(opt.x,".9f")


def levels():
    candidates = list(Scan().locate())
    old = [r for r in candidates if float(r)<CUT]
    need([format(float(r),".8f") for r in old]==list(SEEDS[-3:]),"Pilot mismatch")
    rows = []
    for seed in candidates[len(old):]:
        w,d = solve(seed,20,50)
        v,e = solve(seed,23,56)
        drift = abs(w.k.r-v.k.r)
        worst = max(*d,*e,drift)
        need(worst<1e-8,"Unstable level "+seed)
        rows.append(dict(seed=seed,refined=format(w.k.r,".12f"),
                         errors=[format(x,".3e") for x in (*d,*e,drift)]))
        print(seed,format(worst,".2e"),flush=True)
    return dict(pilot=old,levels=rows,
                inputs=pins("scan239.py","picard230.py","peel227.py","bound235.py"))


if __name__=="__main__":
    write = mode()
    save("scan239.json",encoded(levels()),write)

"""Blind coprime search, with a finer grid than in Study 298.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import fit298 as f
import numpy as np


def locate(rows,knots):
    mats=np.stack([f.projected(rows,k) for k in knots])
    flat=mats.reshape((len(mats),-1))
    w=(-1.)**np.arange(len(knots))*np.sqrt(1-f.NODES**2)
    def score(r):
        t=(r-63.30)/1.01-f.NODES
        if np.min(abs(t))<1e-14:
            M=mats[np.argmin(abs(t))]
        else:
            weights=w/t
            M=((weights/weights.sum())@flat).reshape(mats.shape[1:])
        return f.res(M,f.solve(M))
    grid=np.linspace(f.LO-.001,f.HI+.001,2003)
    y=list(map(score,grid))
    out=[]
    for i in range(1,len(grid)-1):
        if y[i]<min(y[i-1],y[i+1]):
            v=f.minimize_scalar(lambda r:score(r)**2,bracket=tuple(grid[i-1:i+2]),
                                method="brent",tol=1e-12)
            f.check(v.success,"masked Brent")
            if f.LO<=v.x<f.HI:
                out.append([format(v.x,".9f"),float(v.fun)])
    return out


def run():
    f.locate=locate
    return f.run()

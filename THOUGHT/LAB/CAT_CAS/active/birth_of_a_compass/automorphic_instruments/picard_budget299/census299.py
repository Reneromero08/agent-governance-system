"""Third census. Search for a null vector independently of its first entry.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import numpy as np
from scipy.linalg import svdvals
from grade298 import check,ctx,Kernel,minimize_scalar
from picard230 import Odd


def matrix(r):
    ctx.prec,ctx.threads=448,1
    k=Kernel(float(r))
    check(k.error<1e-7,"coverage kernel")
    return Odd(26,k,None).constraints(55,(.507,.591,.645))


def least(M):
    return float(svdvals(M/np.linalg.norm(M,axis=0))[-1])


def run():
    n=18
    nodes=np.cos((np.arange(n)+.5)*np.pi/n)
    w=(-1.)**np.arange(n)*np.sqrt(1-nodes**2)
    mats=np.stack([matrix(63.30+1.01*x) for x in nodes])
    flat=mats.reshape((n,-1))
    def distance(r):
        t=(r-63.30)/1.01-nodes
        if min(abs(t))<1e-14:
            return least(mats[np.argmin(abs(t))])
        a=w/t
        return least(((a/a.sum())@flat).reshape(mats.shape[1:]))
    grid=62.30+np.arange(-1,2502)*.0008
    y=list(map(distance,grid))
    minima=[]
    rows=[]
    for i in range(1,len(grid)-1):
        if y[i-1]>y[i]<y[i+1]:
            v=minimize_scalar(lambda r:distance(r)**2,bracket=tuple(grid[i-1:i+2]),
                              method="brent",tol=1e-12)
            check(v.success,"singular Brent")
            if 62.30<=v.x<64.30:
                minima.append([float(v.x),float(v.fun)])
                if v.fun<1e-12:
                    direct=least(matrix(v.x))
                    rows.append(dict(r=float(v.x),direct=direct))
                    print(v.x,direct,flush=True)
    return dict(minima=minima,rows=rows)

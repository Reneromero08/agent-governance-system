"""Unmasked contour locator. No centers or forecast supplied.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import grade298 as g
import numpy as np


def locate():
    scan=g.Scan(m=26,q=54,angle=1.32,h=.026)
    grid=62.30+(np.arange(-2,1602)+.5)*.00125
    y=list(map(scan.score,grid))
    minima=[]
    for j in range(1,len(grid)-1):
        if y[j-1]>y[j]<y[j+1]:
            v=g.minimize_scalar(lambda x:scan.score(x)**2,bracket=tuple(grid[j-1:j+2]),
                                method="brent",tol=1e-12)
            g.check(v.success,"full Brent")
            if 62.30<=v.x<64.30:
                minima.append([format(v.x,".9f"),float(v.fun)])
    return minima


def run():
    g.locate=locate
    return g.run()

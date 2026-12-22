"""Turn a left observation into an absolute angular ceiling and compare with the phase.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

from math import prod
def cap(n):
    return prod((n+j)**2 for j in range(-5,6,2))/(2*arb.pi())**12

if __name__=="__main__":
    protect(["phase","left"],"orders")
    phase=get("phase")["matches"]
    lo,hi=get("left")
    # 1 - sqrt(2)*(zeta(2)-1) > 0.08 for each normalized branch.
    need(1-arb(2).sqrt()*(arb.pi()**2/6-1)>arb("0.08"),"positivity")
    n=8
    while not cap(n)*arb("0.08")>hi:
        n+=4
    fits=[]
    for m in range(0,n,4):
        phase5=(acb(2,-1)**m/5**(m//2)).real
        if any(phase5.overlaps(unpack(row["trace"])/2) for row in phase):
            fits.append(m)
    out=dict(first_excluded_and_up=n,compatible=fits)
    print(out)
    record("orders",out)

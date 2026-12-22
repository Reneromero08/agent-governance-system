"""Measure the radial response alone, at both arguments.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from integrate import *
guard([],"radial_values")
K=kernel()
q=quad()
a=R(".02")
tail=(66*a-32).exp()/(4*a.sin()).sqrt()
need(tail<R("2e-13"),"small endpoint")
results={h:[[C(0),C(0)] for t in freq] for h in hs}
for j in range(-32*step,end+1):
    y=(R(j)/step).exp()
    k=K(2*pi*y)/step
    phases=turns(j)
    for h in hs:
        right=y**(h+offset)*k
        left=y**(h+2-offset)*k
        for dest,u in zip(results[h],phases):
            dest[0]+=u*right
            dest[1]+=u.conjugate()*left
out={str(h):[[encode(inflate(v,q+tail)) for v in row] for row in results[h]] for h in hs}
save("radial_values",dict(integrals=out,endpoint=tail.str(16),quad=q.str(16)))
print("K",q.str(9),tail.str(9),out["4"][4])

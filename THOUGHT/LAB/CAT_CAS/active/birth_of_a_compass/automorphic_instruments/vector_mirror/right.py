"""Expose only the new input vectors and three requested phase probes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from lattice import *
def get(key,m,t):
    L=Lattice(key,3200)
    f=[L.send(x/radial(m["N"]),50) for x in queries()]
    probes=[encode(L.wave(1/u()+C(0,1/R(t["period"])))[i],48) for i in t["queries"]]
    return dict(first=f,side=probes)
save("right",[get(*z) for z in zip(load("keys"),load("mirrors"),load("acts"))])

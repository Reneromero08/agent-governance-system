"""Answer requests at the selected inversion scale.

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
def get(key,guess):
    need(len(guess["hits"])==1,"scale ambiguous")
    n=guess["hits"][0][0]
    L=Lattice(key,10800)
    def pair(j):
        t=C(1,R(j)/5)
        return [L.send(x/radial(n),75) for x in (t,1/t)]
    return [pair(j) for j in range(1,13)]
save("pairs",[get(k,g) for k,g in zip(load("keys"),load("scale"))])

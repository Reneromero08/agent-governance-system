"""Supply the fixed calibration records.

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
keys=load("keys") if "--check" in sys.argv else [roster(4,5,1),roster(6,7,2)]
save("keys",keys)
def trial(key):
    wave=Lattice(key,1360)
    a=wave.send(1/u(),28)
    return [a,[wave.send(u()/n,28) for n in range(400,2601)]]
save("pilots",list(map(trial,keys)))

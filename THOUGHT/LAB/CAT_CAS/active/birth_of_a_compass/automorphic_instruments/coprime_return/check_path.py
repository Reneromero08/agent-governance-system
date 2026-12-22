"""Compare the chosen branches against the keys after selection.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from design import *
c=load("chosen")
need([r[2] for r in c["sample"]]==[k for k,j in load("key")],"adaptive")
need([r[2] for r in c["tie"]]==[88,94],"tie")
from collections import Counter
print("correct",len(c["sample"]),Counter(r[1] for r in c["sample"]),c["tie"])

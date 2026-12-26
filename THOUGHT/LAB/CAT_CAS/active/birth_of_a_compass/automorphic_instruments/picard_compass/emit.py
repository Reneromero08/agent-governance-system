"""Scramble sites and channels independently. Preserve only within-panel registration.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from core import *
from random import SystemRandom


if __name__=="__main__":
    key=[]
    raw=load("../picard_faces/spatial")
    for i in range(2):
        ids,cols=list(range(16)),list(range(9))
        for group in (ids,cols):
            SystemRandom().shuffle(group)
        key.append([ids,cols])
    if "--check" in sys.argv:
        old=load("maps")
        need(len(old)==2 and all(sorted(ids)==list(range(16)) and sorted(cols)==list(range(9))
                                 for ids,cols in old),"roster")
        key=old
    save("maps",key)
    for i,(ids,cols) in enumerate(key):
        save("panel"+str(i),[[measure(raw[c][j+16*i]) for j in ids] for c in cols])

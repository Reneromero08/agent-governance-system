"""Release projective angles and coarse outer tolerances only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_compass").resolve()))
from core import *
from random import SystemRandom


def compress(z):
    a,h=measure(z)
    radius=1<<(h-1).bit_length()
    return [a,radius] if 2*radius<U else FULL


if __name__=="__main__":
    data=load("train")
    key=list(range(len(data)))
    if "--check" in sys.argv:
        key=load("key")
        need(sorted(key)==list(range(len(data))),"key")
    else:
        SystemRandom().shuffle(key)
    save("key",key)
    save("blind",[[compress(z) for z in data[i]] for i in key])

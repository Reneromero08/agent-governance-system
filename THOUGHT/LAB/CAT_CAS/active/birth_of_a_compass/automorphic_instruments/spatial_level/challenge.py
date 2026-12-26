"""Choose the fresh height only after commitment. The same draw covers all scales.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *
import secrets
import subprocess


if __name__=="__main__":
    for name in ("plan","protocol","sealed"):
        subprocess.run(["sha256sum","--quiet","-c",name+".sha256"],check=True)
    bits=load("coin")["seed"] if "--check" in sys.argv else secrets.randbits(BITS)
    need(0<=bits<1<<BITS,"draw")
    save("coin",dict(seed=bits))

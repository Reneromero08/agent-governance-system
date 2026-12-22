"""Common geometry and units only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_direction").resolve()))
from base import *
ctx.prec=336
pi=arb.pi()
split=ideals[1:3]+ideals[4:]
angles=list(range(-48,49))
def step(n):
    x=arb(n).log()/2
    k=ceil(64*x)
    return k,x/k

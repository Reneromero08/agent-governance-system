"""Common I/O and units only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
ctx.prec=208
pi=arb.pi()
def delta(r):
    x=arb(0,arb(r).upper())
    return acb(x,x)
def timed(t):
    a,b=t
    return acb(1,arb(a)/b)
times=[(1,4),(7,6)]
held=acb(arb(6)/5,arb(137)/100)
def writeball(z):
    return [box(z.real*10**5),box(z.imag*10**5)]
def readball(b):
    return unrect(b)/10**5

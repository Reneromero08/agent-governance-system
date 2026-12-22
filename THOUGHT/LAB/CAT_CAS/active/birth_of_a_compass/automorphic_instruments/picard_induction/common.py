"""Only shared units and indexing.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_direction").resolve()))
from base import *
ctx.prec=320
pi=arb.pi()
masks=[2,5,9,13,17]
def coords(o):
    return [(x,y) for x in range(1,23) for y in range(o,x+1-o) if x*x+y*y<=484]
def loadmask(n,i):
    charts=[{(x,y):unpack([l,h]) for x,y,l,h in d} for d in get("mask"+str(n))[i]]
    for o,d in enumerate(charts):
        need(set(d)=={a for a in coords(o) if norm(a)%n},"retained support")
    return charts

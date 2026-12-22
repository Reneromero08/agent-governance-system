"""Shared units and observation contract.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
from functools import lru_cache
ctx.prec=512
pi=arb.pi()
ideals=[(1,1),(2,1),(1,2),(3,0),(3,2),(2,3),(4,1),(1,4)]
def norm(a):
    return a[0]**2+a[1]**2
def phase(a):
    return acb(a[0],-a[1])**4/norm(a)**2
def divides(a,u):
    x,y=a
    j,k=u
    return (x*j+y*k)%norm(a)==(x*k-y*j)%norm(a)==0
def ceil(x):
    return int(x.upper().ceil().unique_fmpz())
def ball(x):
    return arb(0,arb(x).upper())
def noise(x):
    r=ball(x)
    return acb(r,r)
def mesh(n):
    L=arb(n).log()/2
    d=ceil(L*56)
    return d,L/d
ticks=list(range(-9,0))+list(range(1,10))

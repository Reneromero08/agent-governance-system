"""Common access contract and constants.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from flint import acb,fmpq_poly
from itertools import product
tick=10**17
budget=10**7
sizes=[2003,3251,5003]
heights=[2048,3072,4096,5120,6144]
primes=[23,29,31,37]
grid=1024
pi=arb.pi()
def tail(q,m):
    t=q*(arb(m+1)/m)**2
    need(t<1,"series")
    return m*m*q**m/(1-t)
def err(x):
    return arb(0,x.upper())
def dot(A,B):
    return trace(A*B)/A.nrows()
def rnd(x):
    return int((x*tick+arb(1)/2).floor().unique_fmpz())

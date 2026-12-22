"""Observation format shared across the two processes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
from flint import arb_poly
from itertools import product,combinations
from math import isqrt,gcd
from functools import lru_cache
ctx.prec=320
pi=arb.pi()
primes=[2,3,5,7,11,13,17,19,23]
ticks=list(range(1,10))
scale=10**18
def nearest(x):
    return int((x.mid()+arb(1)/2).floor().unique_fmpz())
def ceil(x):
    return int(x.upper().ceil().unique_fmpz())
def enc(z,q=scale):
    v=[nearest(q*x) for x in (z.real,z.imag)]
    need(abs(z*q-acb(*v))<2,"uncertain digit")
    return v
def dec(v):
    return acb(*(arb(x,2)/scale for x in v))
def ball(x):
    return arb(0,arb(x).upper())
def unit(x):
    return acb(0,x).exp()
def roots(d,p,sgn,t):
    return sgn*unit(-t*arb(d).log()),unit(-t*arb(p).log())
def project(z):
    need(abs(z)>0,"zero")
    return z/z.conjugate()

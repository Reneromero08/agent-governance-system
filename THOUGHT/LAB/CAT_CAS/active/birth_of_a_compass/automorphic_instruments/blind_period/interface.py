"""Readout format and coordinate menu.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=300
ctx.threads=1
from functools import lru_cache
Q=10**36
PRIMES=[2,3,5,7]
K=range(1,5)


def grid():
    ts=[R(x) for x in (".23",".76","1.38","1.94","2.41")]
    return [C("4.25",t) for t in ts+[t+2*R.pi()/R(p).log() for p in PRIMES for t in ts[:2]]]


def tests():
    return [C("3.625","1.117"),C("3.875","-.843")]


def left(grid):
    return [k-(s.conjugate() if anti else s) for k in K for anti in (False,True) for s in grid]+[C("-.5")]


def emit(z):
    return [int((v*Q+R(1)/2).floor().unique_fmpz()) for v in (z.real,z.imag)]


def read(row):
    return C(*(R(v)/Q+R(0,R(1)/Q) for v in row))


def envelope(z):
    return [v.str(58,more=True) for v in (z.real,z.imag)]


def restore(pair):
    return C(*map(R,pair))

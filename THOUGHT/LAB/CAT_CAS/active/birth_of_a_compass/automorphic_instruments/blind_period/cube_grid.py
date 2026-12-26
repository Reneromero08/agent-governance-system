"""The declared complex sample sites.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from interface import *


def bits(i):
    return [p for j,p in enumerate(PRIMES) if i&(1<<j)]


def places():
    for m in range(16):
        t=R(".31")+sum(2*R.pi()/R(p).log() for p in bits(m))
        for j in range(17):
            yield t+R(".04")*j

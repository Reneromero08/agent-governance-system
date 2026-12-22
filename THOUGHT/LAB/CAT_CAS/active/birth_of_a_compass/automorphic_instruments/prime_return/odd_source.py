"""The norm-13 lattice. No exposure of the discriminant or later primes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
# J=(13,omega-5), so z=(26x-9y+i sqrt(4027)y)/(2 sqrt(13)).
def raw(n):
    s=0
    for y in range(isqrt(52*n//4027)+1):
        b=52*n-4027*y*y
        r=isqrt(b)
        if r*r!=b:
            continue
        for t in set([r,-r]):
            if (t+9*y)%26==0 and (y or t>0):
                s+=t*t-4027*y*y
    m=(10**6*s+26)//52
    need(abs(52*m-10**6*s)<=52,"error")
    return m
save("odd",dict(p=13,raw=[raw(13),raw(169)]))

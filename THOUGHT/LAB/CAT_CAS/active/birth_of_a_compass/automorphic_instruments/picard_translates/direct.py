"""Benchmark with six named rays and unit local determinant supplied.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from reader import *
def known(r,a):
    n=norm(a)
    root=arb(n).sqrt()
    cap=root+1/root
    lam=ball(cap)
    w=phase(a)/root
    for stage in range(4):
        for j,d,e in r:
            x=w*harmonic(n,j)
            c=(d*(1+x*x)).imag
            t=(d*x).imag
            limit=e*min(2+arb(2)/n,abs(1+x*(x-lam)).upper())
            if abs(c-t*lam)>limit:
                return None
            if not t.contains(0):
                h=(c+ball(limit))/t
                if not lam.overlaps(h):
                    return None
                lam=lam.intersection(h)
    return box(lam)
def decide(packet):
    r=rows(packet,False)
    return [[i,z] for i,a in enumerate(split) if (z:=known(r,a))]
if __name__=="__main__":
    protect(["directions"],"direct")
    record("direct",[decide(p) for p in get("directions")])

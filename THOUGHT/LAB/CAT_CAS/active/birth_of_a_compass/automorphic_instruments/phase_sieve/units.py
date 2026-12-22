"""Instrument geometry and interval codec.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
ctx.prec=160
pi=arb.pi()
ticks=[0,1]+list(range(4,4097,4))
def gam(t):
    return acb(arb(1)/2,t).lgamma().imag-t*(2*pi).log()
def angle(z):
    return (z/z.conjugate()).arg()
def measure(z,t):
    need(z.real.rad()+z.imag.rad()<arb("1e-9"),"source ball")
    def roundpart(x):
        return arb(int((x.mid()*10**6+arb(1)/2).floor().unique_fmpz()))/10**6
    q=acb(roundpart(z.real),roundpart(z.imag))
    if not abs(q)>arb(1)/50:
        return None
    u=q*acb(0,gam(t)).exp()
    a=angle(u)
    k=int((a.mid()*10000+arb(1)/2).floor().unique_fmpz())
    need(abs(angle(z*acb(0,gam(t)).exp()*acb(0,-arb(k)/20000).exp()))<arb(2)/10000,"phase fee")
    return k

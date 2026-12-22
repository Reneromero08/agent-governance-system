"""Open the cusp dictionary only after the communication rule is frozen.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from math import gcd

def rounded(x):
    n=int((x.mid()+arb(1)/2).floor().unique_fmpz())
    need(abs(x-n)<arb("0.01"),"unresolved cusp")
    return n

def label(t):
    rates=[(observation(a)/observation(b)).log()/pi for a,b in zip(*t,strict=True)]
    q=rounded(1/min(rates))
    r=[rounded((q*x).sqrt()) for x in rates]
    need(sorted(r)==[j for j in range(1,q//2+1) if gcd(j,q)==1],"residues")
    return [q,r]

if __name__=="__main__":
    protect(["tips"],"decoded")
    record("decoded",[label(t) for t in get("tips")])

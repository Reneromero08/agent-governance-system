"""Post-score check of the ideal leakage spectrum. Arithmetic labels are open here.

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
from flint import dirichlet_char
from math import gcd,isqrt
from fractions import Fraction
from collections import Counter

def amount(q,c):
    f=int(c.conductor())
    m=q//f
    incoherent=gcd(m,f)>1 or any(m%(j*j)==0 for j in range(2,isqrt(m)+1))
    gain=0 if incoherent else f
    indices=[a for a in range(1,q//2+1) if gcd(a,q)==1]
    def energy(b):
        t=sum(2*c(a)*(2*pi*a*b/q).sin() for a in indices)
        return t.real*t.real+t.imag*t.imag
    seen=sum(energy(b) for b in indices)
    unseen=sum(energy(b) for b in range(1,q//2+1) if gcd(b,q)!=1)
    need(abs(seen-len(indices)*gain)<tol and abs(unseen-len(indices)*(q-gain))<tol,"energy")
    return str(Fraction(gain,q))

if __name__=="__main__":
    out=[]
    for row in get("scores"):
        q=row["q"]
        values=Counter(amount(q,dirichlet_char(q,c["id"])) for c in row["characters"])
        need(values["1"]==row["m"]-row["d"],"loss rank")
        out.append([q,dict(values)])
    print(out)
    record("angles",out)

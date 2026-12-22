"""Exact Gaussian residue and stabilizer tests for the spatial theorem.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gaussian.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test whether a prime norm deletion can erase a Picard wave
OFF-FRAME: full Gaussian level one, all retained spatial Fourier modes, no angular folding
"""
from math import isqrt
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import need,save


def mul(x,y):
    a,b=x
    c,d=y
    return a*c-b*d,a*d+b*c


def norm(x):
    return x[0]**2+x[1]**2


def divides(x,y):
    return all(a%norm(x)==0 for a in mul((x[0],-x[1]),y))


def audit():
    rows=[]
    for p in range(2,101):
        if any(p%q==0 for q in range(2,isqrt(p)+1)):
            continue
        if p==2:
            factors=[(1,1)]
        elif p%4==3:
            factors=[(p,0)]
        else:
            a,b=next((a,b) for a in range(1,isqrt(p)+1) for b in range(1,a) if a*a+b*b==p)
            factors=[(a,b),(a,-b)]
        # Character exp(2 pi i Re(mu / pi)). Its numerator vanishes mod norm(pi).
        hidden=0
        for a in range(p):
            for b in range(p):
                hit=any(divides(pi,(a,b)) for pi in factors)
                killed=any((a*u+b*v)%norm((u,v))==0 for u,v in factors)
                need(not hit or killed,"forward character implication")
                if p%4==3 and (a,b)==(0,1):
                    need(killed and not hit,"inert converse must fail")
                need(hit==(norm((a,b))%p==0),"support")
                hidden+=int(hit)
        B=(1,0)
        for pi in factors:
            B2=mul(B,B)
            need(not divides(pi,B2),"integral trace")
            # Conjugate lower(B^2) by upper(1/q), q|B. Need B^2/q and B^2/q^2 integral.
            need(divides(B,B2) and divides(mul(B,B),B2),"conjugation")
            B=mul(B,pi)
        if len(factors)==2:
            need(hidden==2*p-1,"two lines")
            need(not divides(factors[0],factors[1]) and not divides(factors[1],factors[0]),"separation")
        rows.append(dict(prime=p,factors=[list(z) for z in factors],hidden=hidden))
    return dict(rows=rows,residues=sum(r["prime"]**2 for r in rows))


if __name__=="__main__":
    result=audit()
    print("Gaussian primes grouped over",len(result["rows"]),"rational primes,",result["residues"],"residue pairs")
    save("gaussian",result,"--check" in sys.argv)

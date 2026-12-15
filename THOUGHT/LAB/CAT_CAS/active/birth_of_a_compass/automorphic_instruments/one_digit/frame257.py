"""Certify signed frame bounds and a one-slice contraction at real part seven.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh frame257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import prod,isqrt
from pathlib import Path
from flint import arb,ctx

from atlas256 import norms,MAX
from bridge256 import powers
from thin256 import factor
from transfer252 import angle
from peel227 import lock,need,save,mode,digest,encoded

SITES = 49152
H = F(91,100)
TICKS = 10**18
RHO = F(7,16)
DELTA = F(1,7)


def ball(x):
    return arb(x.numerator)/x.denominator


def upper(x):
    return int((x*TICKS).upper().ceil().unique_fmpz())


def fejer():
    # For frequency differences in [-pi,pi], K <= (pi/Md)^2,
    # d distance modulo 2pi. Enclose only close positive pairs.
    S = norms()[1:]
    f = [ball(H)*(arb(n)/5).log()/2 for n in S]
    need(f[0]>arb(1)/32 and 2*(arb.pi()-f[-1])>arb(1)/32 and
         ball(H)/26>arb(1)/32,"Folded gap")
    # ln(13/12)>=1/13. Hence ratio >=13/12 is far too.
    far = upper((arb.pi()*32/SITES)**2)
    dc = 2*len(S)*far
    bounds = [dc]*len(S)
    near = 0
    for i,n in enumerate(S):
        for j in range(i+1,len(S)):
            if 12*S[j]>=13*n:
                break
            x = (f[j]-f[i])/2
            k = ((SITES*x).sin()/(SITES*x.sin()))**2
            v = upper(k)
            bounds[i] += v-far
            bounds[j] += v-far
            near += 1
    bound = max([dc,*bounds])
    need(F(bound,TICKS)<DELTA,"Signed Gram row sum")
    return dict(sites=SITES,step=str(H),dc=dc,upper=bound,dimension=2*len(S)+1,
                critical=S[bounds.index(bound)] if bound>dc else 5,near=near,
                rows=digest(encoded(bounds)))


def dominance():
    # Every Gaussian factor of multiplicity k has |U_k(w/2)|<=k+1.
    # At m=2^j*5 the pair above 5 occurs once and cancels the anchor.
    anchor = abs(angle((2,1),64)[1])/5
    terms = dict.fromkeys(norms()[1:],F(0))
    for a in range(2,69):
        for b in range(1,min(a-1,isqrt(MAX-a*a))+1):
            n = a*a+b*b
            if n==5 or all(q%4!=1 for q in factor(n)):
                continue
            v = prod(e+1 for e in powers(a,b).values())
            need(v==prod(e+1 for e in powers(a,-b).values()),"Conjugate divisor count")
            terms[n] += 2*v*abs(angle((a,b),64)[1])/anchor
    ramified = {}
    for j in range(1,10):
        n = 5*2**j
        need(n in terms and (2*n<=MAX or j==9),"Powers of two")
        terms[n] = F(j+1)
        ramified[n] = j+1
    z = {n:upper(ball(v)*(arb(5)/n)**3*(arb(5)/n).sqrt()) for n,v in terms.items()}
    s = sum(z.values())
    need(F(s,TICKS)<RHO,"Insufficient damping")
    return dict(mass=s,terms=digest(encoded(z)),powers=ramified,
                largest=sorted([(w,n) for n,w in z.items()],reverse=True)[:8])


def constants():
    # Lower bounds on sqrt((1-delta)/2), upper on sqrt(1+delta).
    A,B = F(654,1000),F(107,100)
    need(A*A<(1-DELTA)/2 and B*B>1+DELTA,"Gram constants")
    k = B*RHO/A
    inverse = (1-RHO**2)/(A-RHO*B)
    need(0<k<F(18,25) and 0<inverse<F(9,2),"Contraction")
    return dict(alpha=str(1/(1-RHO**2)),q=str(k),inverse=str(inverse))


def certify():
    ctx.prec,ctx.threads = 128,1
    return dict(frame=fejer(),dominance=dominance(),scale=TICKS,constants=constants())


if __name__=="__main__":
    create = mode()
    src = {f:digest(lock(f)) for f in ("atlas256.py","bridge256.py","thin256.py",
                                       "transfer252.py","peel227.py")}
    src["frame257.py"] = digest(Path(__file__).read_bytes())
    rec = certify()
    print(rec)
    save("frame257.json",encoded(dict(inputs=src,**rec)),create)

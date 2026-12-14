"""Bound leakage of a common grid of log-magnitude readings, with exact integer rounding.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -I -S -B shared_log.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: normalized degree-two Euler product, one probe grid for every prime
OFF-FRAME: finite coefficient recovery assuming a local-root growth envelope

This standalone arithmetic checker needs only Python 3.8+. See SHARED_LOG.md
for the Fourier argument. No stored wave, gas reading, or Maass table enters.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt

LIMIT, A, S = 163, 132, 10**10
T = Q(1,100000)
NOISE, FAR = 2*T/(1-T), Q(14,2**24)
ORDERS = (2,4,6,8,10,12,14,16)


def needs(x):
    if not x:
        raise ArithmeticError("Invalid bound")


def prime(n):
    return n>=2 and all(n%d for d in range(2,isqrt(n)+1))


P = tuple(n for n in range(2,LIMIT+1) if prime(n))


def powers(n):
    for q in range(2,n+1):
        if prime(q):
            x,k = q,1
            while x<=n:
                yield x,k
                x *= q
                k += 1


POWERS = dict(sorted(powers(2*LIMIT)))


def root(n,k):
    x,y = 0,1<<((n.bit_length()+k-1)//k)
    while y-x>1:
        z = (x+y)//2
        if z**k<=n:
            x = z
        else:
            y = z
    needs(x**k<=n<(x+1)**k)
    return x


@lru_cache(None)
def amplitude(n):
    # 2 / (k*n^(9/7)), the common envelope for the cosine coefficients.
    k = POWERS[n]
    y = root((2*S)**7//(n**9*k**7),7)+1
    needs((y-1)**7*n**9*k**7<=(2*S)**7<y**7*n**9*k**7)
    return Q(y,S)


@lru_cache(None)
def scale(p):
    # Upper bound on p^(7/5).
    y = root(S**5*p**7,5)+1
    needs((y-1)**5<=S**5*p**7<y**5)
    return Q(y,S)


@lru_cache(None)
def local(p,r):
    # For the non-target prime powers below 2p, |log(n/p)| >= 2|n-p|/(n+p).
    # Multiply the leakage bound by M^r before upward rounding.
    total = 0
    for n in POWERS:
        if n>2*p:
            break
        if n!=p:
            k = amplitude(n)*Q(n+p,6*abs(n-p))**r
            total += -((-S*k)//1)
    return Q(total,S)


def cost(r,m):
    return 1+r*(A*m-1)//2


def envelope(p,r,m):
    # 32 covers the denominator, the mirror cosines, and n>2p below the split.
    return scale(p)*(NOISE+FAR+(32+local(p,r))/m**r)


def design(r):
    floor = Q(3,100)
    # A passing width must satisfy m^r >= max of the following fractions.
    levels = [((32+local(p,r))/(floor/scale(p)-NOISE-FAR),p) for p in P]
    value,bottleneck = max(levels)
    needs(all(x>0 for x,_ in levels))
    m = root(value.numerator//value.denominator,r)
    m += int(m**r<value)
    worst,p = max((envelope(p,r,m),p) for p in P)
    needs(m>1 and worst<=floor<envelope(bottleneck,r,m-1))
    return dict(order=r,m=m,length=A*m,queries=cost(r,m),worst=str(worst),prime=p,bottleneck=bottleneck)


def verify():
    # log(2)<.7, log(163)<6, so log(2^84 * 163)<65<A/2.
    from math import factorial
    for a,n in ((Q(7,10),2),(Q(6),163)):
        needs(sum(a**k/factorial(k) for k in range(10))>n)
    needs(A==132 and 65<A//2 and len(P)==38 and P[-1]==LIMIT)
    needs(len(POWERS)==len(list(powers(2*LIMIT))) and all(p in POWERS for p in P))
    needs(Q(7,5)-Q(7,64)>=Q(9,7))
    choices = [design(r) for r in ORDERS]
    return min(choices,key=lambda z:z["queries"]),choices


if __name__=="__main__":
    best,rows = verify()
    for z in rows:
        print("order",z["order"],"width",z["m"],"samples",z["queries"],
              "upper error",float(Q(z["worst"])),"at",z["prime"])
    print("Smallest checked design",best["queries"],"distinct nonnegative heights")
    print("One shared log-magnitude grid for all",len(P),"primes through",LIMIT)

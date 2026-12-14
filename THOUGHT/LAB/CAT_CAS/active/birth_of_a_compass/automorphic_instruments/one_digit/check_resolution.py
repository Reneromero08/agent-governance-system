"""Verify the 31/37 resolution break using only Python 3.8+ and exact fractions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_resolution.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 compare a gas reading with the precision of a hidden coefficient
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a one-parameter Euler factor with a known background
OFF-FRAME: estimates the free coefficient from normalized ratios

All other factors are known. Cancel the common background. For
u=p^(-5/2), v=p^(-s), D(x,z)=1-x*z+z^2, use R(x)=D(x,u)/D(x,v).
A fit means abs(R(x)-Z) < T*abs(Z), with Z nonzero and -2<=x<=2.

1. Through 31 take s=2.5+i. Any two fits a,b must satisfy
   abs(R(a)-R(b))/(abs(R(a))+abs(R(b))) < T/(1-T).
   Cross multiplication gives numerator abs((b-a)*(u-v)*(1-u*v)).
   For gap >=.06 the contrast is at least
   .03 * abs(u-v) * (1-u^2) / (1+u)^4. The code checks the latter
   exceeds T/(1-T). Thus midrange error is at most .03.

2. From 37 take a=-.04 and b=+.04. Use Z=(R(a)+R(b))/2 at every s.
   Both errors relative to Z are the modulus of
   .04*(u-v)*(1-u*v) / ((1+u^2)*(1+v^2)-.04^2*u*v).
   The denominator has modulus >= 1-u^4-.04^2*u^2 for abs(v)<=u.
   The upper bound below increases with u, so checking 37 covers
   every larger prime and every s with real part >=2.5. Two weights
   .08 apart are incompatible with one estimate accurate to .03.

This checks the inequalities for a freely variable local factor.
It makes no assertion that the two examples are Maass eigenforms.
"""
from fractions import Fraction as Q
from math import factorial, isqrt

T, E, H = Q(1,100000), Q(3,100), Q(4,100)


def require(test):
    if not test:
        raise ArithmeticError("Certificate failed")


def power(p):
    s = 10**14
    n = isqrt(s*s//p**5)
    require(n*n*p**5 <= s*s < (n+1)**2*p**5)
    return Q(n,s),Q(n+1,s)


def atanh(z):
    # Odd power series and geometric remainder for 0 <= z <= 1/3.
    require(0<=z<=Q(1,3))
    low = sum(z**j/j for j in range(1,24,2))
    return low, low+z**25/(25*(1-z*z))


def sine(p):
    # log(p)/2 = k*atanh(1/3) + atanh((p-2^k)/(p+2^k)).
    k = p.bit_length()-1
    a,b = atanh(Q(1,3))
    c,d = atanh(Q(p-2**k,p+2**k))
    l,r = k*a+c,k*b+d
    require(0<l<r<2)
    # On [0,2] the alternating terms decrease. End with a negative one.
    lower = sum(l**j/factorial(j) for j in (1,5,9))
    lower -= sum(r**j/factorial(j) for j in (3,7,11))
    require(0<lower<1)
    return lower


def contrast(p):
    l,r = power(p)
    # abs(u-v) = 2*u*sin(log(p)/2) at imaginary part one.
    return E*2*l*sine(p)*(1-r*r)/(1+r)**4


def check():
    primes = [p for p in range(2,38) if all(p%d for d in range(2,isqrt(p)+1))]
    require(primes[-2:]==[31,37] and len(primes)==12)
    floor,p = min((contrast(p),p) for p in primes[:-1])
    require(p==31 and floor>Q(1108,10**8)>T/(1-T))
    r = power(37)[1]
    denominator = 1-r**4-H*H*r*r
    require(denominator>0 and H>E)
    ceiling = 2*H*r*(1+r*r)/denominator
    require(ceiling<T)
    print("First 11 primes, one site. Minimum certified contrast at",p,
          "exceeds %.6f ppm." % ((10**12*floor//1)/10**6))
    print("All primes >=37, every allowed site. Common midpoint error",
          "below %.6f ppm." % ((10**12*ceiling//1+1)/10**6))
    print("PASS. At 10 ppm the +/-0.03 guarantee ends at prime 31.")


if __name__=="__main__":
    check()

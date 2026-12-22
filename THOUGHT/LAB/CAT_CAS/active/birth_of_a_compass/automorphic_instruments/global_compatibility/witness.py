"""Exact existence certificate for a mismatch beyond a finite panel.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B witness.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theory and a constructive obstruction using Gaussian Hecke characters
OFF-FRAME: a finite observation map on Euler data, no spectral search
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import sys
import json

BASE = 50000
DIM = 10


def require(b, tag):
    if not b:
        raise ValueError(tag)


def split_primes():
    # Deterministic, spread in angle and norm. Each search increases the
    # real coordinate until the norm is prime.
    for x0, y in [(225,21),(218,71),(199,134),(142,218),(32,263),
                  (273,105),(224,228),(131,307),(363,69),(205,357)]:
        for x in range(x0,x0+200):
            p = x*x + y*y
            if p>BASE and all(p%d for d in range(2,isqrt(p)+1)):
                yield x,y,p
                break
        else:
            raise ValueError("no prime")


def mul(z,w):
    x,y = z
    a,b = w
    return x*a-y*b,x*b+y*a


def phase4(t):
    x,y,p = t
    a,b = mul((x,y),(x,y))
    c,d = mul((a,b),(a,b))
    return F(c,p*p),F(d,p*p)


def ratio_coeff(t,n,k):
    # z/(1-cz+z^2) = 1/(1/z+z-c), z=exp(-in theta)*N^(-k).
    r = t[2]**k
    w = phase4(t)
    x,y = mul(w,w) if n else (1,0)
    a,b = x*(r+F(1,r))-2*w[0], y*(r-F(1,r))
    u,v = a/(a*a+b*b), -b/(a*a+b*b)
    require((u*u+v*v)*BASE**(2*k)<=4,"coefficient bound")
    return u,v


def inv(m):
    n = len(m)
    a = [row[:] + [F(i==j) for j in range(n)] for i,row in enumerate(m)]
    for j in range(n):
        pivot = next((i for i in range(j,n) if a[i][j]),None)
        require(pivot is not None,"rank")
        a[j],a[pivot] = a[pivot],a[j]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(n):
            if i!=j:
                a[i] = [x-a[i][j]*y for x,y in zip(a[i],a[j],strict=True)]
    b = [row[n:] for row in a]
    for i,row in enumerate(b):
        for j,col in enumerate(zip(*m)):
            require(sum(x*y for x,y in zip(row,col,strict=True))==int(i==j),"inverse")
    return b


def ceiling_power(x):
    n = F(1)
    while n<x:
        n *= 2
    return n


def certificate():
    primes = list(split_primes())
    require(len(primes)==len(set(p for _,_,p in primes))==DIM,"norms")
    slack = min(2-abs(2*phase4(t)[0]) for t in primes)
    layout = [(n,k,d) for k in range(1,4) for n,d in [(0,0),(8,0),(8,1)]]
    layout.append((0,4,0))
    m = [[-BASE**k*ratio_coeff(t,n,k)[d] for t in primes] for n,k,d in layout]
    b = inv(m)
    B = ceiling_power(max(sum(map(abs,r)) for r in b))
    rho = F(1,2)
    def contraction(r):
        return B*2*DIM*((1+2*r/BASE)**(DIM-1)-1)
    while rho>=slack or contraction(rho)>F(1,4):
        rho /= 2
    target = rho/(2*B)
    h = target/BASE**4
    require(slack>rho and contraction(rho)<=F(1,4) and B*target<=rho/2,"ball")
    # Coordinates of the first iterate give a bound on nonzero changes
    # after accounting for the entire nonlinear remainder.
    linear = [r[-1]*target for r in b]
    require(max(map(abs,linear))<=rho/2 and any(linear),"direction")
    def remainder(n,k,d):
        re,im = F(1),F(0)
        for x,t in zip(linear,primes,strict=True):
            u,v = ratio_coeff(t,n,k)
            re,im = mul((re,im),(1-x*u,-x*v))
        return BASE**k*(re-1 if d==0 else im)
    residual = [remainder(*r) for r in layout]
    residual[-1] -= target
    step = max(abs(sum(x*y for x,y in zip(row,residual,strict=True))) for row in b)
    radius = 1/ceiling_power((1-contraction(rho))/step)*2
    require(step<=radius*(1-contraction(rho)) and min(map(abs,linear))>radius,"all edited")
    def odd_ratio(s):
        # Rational interval enclosure of the inverse ratio at n=0.
        lo = hi = F(1)
        for t,x in zip(primes,linear,strict=True):
            den = 10**24
            l = F(isqrt(t[2]**s*den**2),den)
            u = l+F(1,den)
            c = 2*phase4(t)[0]
            left,right = l+1/l-c,u+1/u-c
            require(0<left<right and l>1,"reciprocal")
            terms = [1-v/w for v in (x-radius,x+radius) for w in (left,right)]
            require(min(terms)>0,"factor")
            lo *= min(terms)
            hi *= max(terms)
        return 1/hi,1/lo
    left,right = odd_ratio(1),odd_ratio(3)
    diff = left[0]-right[1],left[1]-right[0]
    scale = 10**14
    gap = [int(diff[0]*scale),int(diff[1]*scale)+1]
    require(gap[0]>0,"second mismatch")
    return dict(edited=DIM,linear_enclosure_radius=str(radius),
                ratio_minus1_minus_ratio3_times_1e14=gap,
                ideals=primes,scaled_rows=layout,rank=len(m),inverse_bound=int(B),
                radius=str(rho),coefficient_slack=str(slack),
                contraction_upper=str(contraction(rho)),target=str(target),
                denominator_delta_at_8=str(h),ratio_at_8=str(1/(1+h)),
                ratio_at_minus_6="1",matching_s=[-4,-2,2,4,6],
                matching_n=[-8,0,8],min_norm=min(p for _,_,p in primes)),b


if __name__=="__main__":
    result,_ = certificate()
    raw = (json.dumps(result,sort_keys=True,indent=1)+"\n").encode()
    path = Path("witness.json")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    else:
        require(sys.argv[1:]==["--check"] and raw==path.read_bytes(),"replay")
    print("rank",result["rank"],"radius",result["radius"],"defect",result["denominator_delta_at_8"])

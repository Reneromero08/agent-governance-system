"""Verify all paired-angle obstructions with Python integers and fractions alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh certify233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from math import comb,factorial,isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N = 158
S = 10**6
R = 10**15
F = 10**21
UNIT = R*S*S
# 9.96 ppm on each side after centering the quadratic polynomial.
BUDGET = UNIT*996//10**8


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def primes(H):
    return [(a,b) for a in range(2,H+1) for b in range(1,a)
            if all((a*a+b*b)%k for k in range(2,isqrt(a*a+b*b)+1))]


def near(u,v):
    return (2*u+v)//(2*v)


def logarithm(t):
    # log((1+t)/(1-t)), with t at most 1/3.
    require(0<=t<=Q(1,3),"Series range")
    return 2*sum(t**j/j for j in range(1,60,2))


def phase(n):
    k = n.bit_length()-1
    x = (k*logarithm(Q(1,3))+logarithm(Q(n-2**k,n+2**k)))/40
    x = Q(round(x*F),F)
    require(0<x<Q(3,20),"Phase range")
    c = sum((-1)**j*x**(2*j)/factorial(2*j) for j in range(11))
    s = sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(11))
    return round(c*F),round(s*F)


def columns(a,b):
    # Complex multiplication over Z. At index m the exact angular
    # direction has numerator (a+i*b)^(4m) and denominator n^(2m).
    n = a*a+b*b
    c,s = phase(n)
    x,y = a*a-b*b,2*a*b
    x,y = x*x-y*y,2*x*y
    h,k,l = 1,0,1
    B = n**3
    def coefs(u):
        denom = (B*B-1)**2*F*F + 4*B*B*u*u
        real = B*(B*B+1)*u*F
        im2 = B*B*(B*B-1)**2*F*F*(F*F-u*u)
        return near(R*real,denom),near(R*(real*real-im2),2*denom*denom)
    for _ in range(N+1):
        yield coefs(near(h*c-k*s,l)),coefs(near(h*c+k*s,l))
        h,k,l = h*x-k*y,h*y+k*x,l*n*n


def model():
    p = primes(12)
    require(p[:len(primes(8))]==primes(8) and p[:len(primes(5))]==primes(5),"Order")
    values = [list(columns(*z)) for z in p]
    matrix = {}
    for m in range(-N,N+1):
        matrix[m] = tuple(v[abs(m)][i] for v in values
                          for i in ((0,1) if m>=0 else (1,0)))
    # Combine the Taylor remainder after the quadratic term with
    # a 2/R allowance on both precomputed coefficients per column.
    tail = Q(0)
    mass = Q(0)
    for a,b in p:
        r = Q(1,(a*a+b*b)**3)
        u = Q(1,20) if (a,b)==(2,1) else Q(2)
        v = u*r/(1-r*r)
        tail += 2*(v**3/(3*(1-v))+2*(u+u*u)/R)
        mass += 2*v/(1-v)
    require(tail<Q(1,10**9) and mass<Q(1,100),"Analytic budget")
    return matrix,tail,mass


def unpack(row):
    i,j,k,H,kind,*coords = row
    require(0<i<j<k<=N and (i|j|k)%2 and H in (5,8,12),"Seed")
    require(kind in ("odd","mix","lp"),"Encoding")
    v = [30001]+coords
    if kind=="odd":
        v = [a for b in v for a in (b,-b)]
    require(len(v)==2*len(primes(H)) and all(type(x) is int and
            abs(x)<=(S//20 if h<2 else 2*S) for h,x in enumerate(v)),"Box")
    return (0,i,j,k,-i,-j,-k),v


def evaluate(matrix,seed,v):
    # No floating point, linear programming or dependence on generator masks.
    # Combine even and odd powers of the weights in exact integer units.
    z = [(x*S,x*x) for x in v]
    def pair(m):
        a = b = 0
        for (x,xx),(c,d) in zip(z,matrix[m]):
            a += x*c
            b += xx*d
        return a+b,b-a
    centers = {}
    for e in (0,1):
        vals = [pair(m) for m in seed if m%2==e]
        centers[e] = tuple(min(column)+max(column) for column in zip(*vals,strict=True))
    largest = max(abs(x) for row in centers.values() for x in row)
    require(largest*50<UNIT*2,"Parity offset")
    def fits(m):
        a,b = pair(m)
        x,y = centers[m%2]
        return max(abs(2*a-x),abs(2*b-y)) < 2*BUDGET
    require(all(fits(m) for m in seed),"Seed failed")
    hits = [m for m in range(1,N+1) if fits(m) and fits(-m)]
    return hits,largest


def prove(d):
    require((d["scale"],d["first"])==(S,30001),"Scale")
    matrix,tail,mass = model()
    # Each unordered pair holds a bitset of all larger third indices
    # unresolved by previous certificates. Start with ALL triples.
    indices = range(1,N+1)
    allbits = (1<<(N+1))-1
    left = {(i,j):allbits^((1<<(j+1))-1) for i,j in combinations(indices,2)}
    before = sum(v.bit_count() for v in left.values())
    require(before==comb(N,3),"Census")
    even = sum(1<<k for k in range(2,N+1,2))
    for i,j in combinations(range(2,N+1,2),2):
        left[i,j] &= ~even
    live = sum(v.bit_count() for v in left.values())
    require(before-live==comb(N//2,3),"Parity count")
    types = Counter()
    covered = Counter()
    high = largest = 0
    digest = sha256()
    for row in d["rows"]:
        seed,v = unpack(row)
        hits,off = evaluate(matrix,seed,v)
        high = max(high,len(hits))
        largest = max(largest,off)
        mask = sum(1<<k for k in hits)
        digest.update(mask.to_bytes(20,"little"))
        types[row[4]] += 1
        for a,b in combinations(hits,2):
            old = left[a,b]
            covered[row[4]] += (old&mask).bit_count()
            left[a,b] = old&~mask
    require(not any(left.values()) and sum(covered.values())==live,"Uncovered triple")
    # If |log(Y/Z)| < L then |Y/Z - 1| <= L/(1-L).
    L = Q(BUDGET,UNIT)+tail
    price = L/(1-L)
    require(price<Q(1,100000),"Relative report")
    def upper(f):
        return -((-f*10**18)//1)
    return dict(first=30001,scale=S,triples=before,even=before-live,certificates=types,
                newly_covered=covered,largest_set=high,uncovered=0,
                peak_offset=upper(Q(largest,2*UNIT)),mass=upper(mass),tail=upper(tail),
                log=upper(L),relative=upper(price),unit=10**18,mask_digest=digest.hexdigest())


def run(write):
    src = {s:sha256((ROOT/s).read_bytes()).hexdigest()
           for s in ("certify233.py","cover233.py","cover233.json")}
    data = prove(json.loads((ROOT/"cover233.json").read_bytes()))
    payload = (json.dumps(dict(inputs=src,**data),indent=2,sort_keys=True)+"\n").encode()
    dst = ROOT/"certify233.json"
    if write:
        with dst.open("xb") as f:
            f.write(payload)
    require(payload==dst.read_bytes(),"Certificate drift")
    print(data)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group(required=True)
    for flag in ("write","check"):
        grp.add_argument("--"+flag,action="store_true")
    run(ap.parse_args().write)

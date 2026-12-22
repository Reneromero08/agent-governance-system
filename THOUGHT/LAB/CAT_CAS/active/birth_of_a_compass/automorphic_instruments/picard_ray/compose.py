"""Exact Gaussian checks for a squarefree modulus and its local reversals.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import sys


def need(t,msg):
    if not t:
        raise ValueError(msg)


@dataclass(frozen=True)
class Z:
    x:int
    y:int=0

    def __add__(s,t):
        return Z(s.x+t.x,s.y+t.y)

    def __sub__(s,t):
        return Z(s.x-t.x,s.y-t.y)

    def __mul__(s,t):
        return Z(s.x*t.x-s.y*t.y,s.x*t.y+s.y*t.x)

    def norm(s):
        return s.x*s.x+s.y*s.y

    def __divmod__(s,t):
        u = s*Z(t.x,-t.y)
        q = Z(round(Fraction(u.x,t.norm())),round(Fraction(u.y,t.norm())))
        return q,s-q*t

    def by(s,t):
        a,r = divmod(s,t)
        need(r==O,"not divisible")
        return a

    def mod(s,t):
        # Half-open fundamental cell, independent of the lift.
        u = s*Z(t.x,-t.y)
        v = Z(u.x//t.norm(),u.y//t.norm())
        return s-v*t

    def inv(s,t):
        a,b,u,v = s,t,I,O
        while b!=O:
            q,r = divmod(a,b)
            a,b,u,v = b,r,v,u-q*v
        need(a.norm()==1,"not coprime")
        return u.by(a).mod(t)


O,I = Z(0),Z(1)


def det(a,b,c,d):
    need(a*d-b*c==I,"determinant")


def local(b,c):
    # A has rows (b*h,l/b) and (b*g,b*h). Check on every unit.
    g = c*c
    h = b.inv(g*g)
    l = (b*b*h*h-I).by(g)
    det(h,l,g,b*b*h)
    for v in (b*h-I,l):
        v.by(g)
    q = b.norm()
    units = {Z(i,j).mod(b) for i in range(q) for j in range(q)}-{O}
    need(len(units)==q-1,"field size")
    pi = {}
    for a in units:
        d = (O-g*g*a).inv(b)
        pi[a] = d
        # Lift d so d=a modulo c^2, without changing d modulo b.
        d = d+b*((a-d)*h).mod(g)
        # T_a A T_{-d} in Gamma(c^2).
        left = b*h+a*g
        upper = (l-left*d).by(b)+a*h
        right = b*h-g*d
        det(left,upper,b*g,right)
        for v in (left-I,upper,right-I,b*g):
            v.by(g)
    need(all(pi[pi[a]]==a for a in units),"permutation")
    # Move each generator of translations by x/c through A D^{-1}.
    # For general x the last numerator is a linear plus quadratic
    # polynomial, both coefficients checked separately.
    (b*b*h-h*b*b).by(c)
    (g*b*b).by(c*c)
    for x in (I,Z(0,1),Z(2,-3)):
        y = b*b*x
        left = h+(x*g).by(c)
        right = b*b*h-(g*y).by(c)
        upper = l+(x*b*b*h-left*y).by(c)
        det(left,upper,g,right)
    return len(pi)


def audit():
    primes = [Z(1,1),Z(2,1),Z(2,-1),Z(3),Z(3,2),Z(3,-2)]
    tests = 0
    units = 0
    for b in primes:
        others = [x for x in primes if x!=b]
        for bits in product((0,1),repeat=len(others)):
            c = I
            for use,x in zip(bits,others,strict=True):
                if use:
                    c = c*x
            units += local(b,c)
            tests += 1
        try:
            b.inv(b*b)
        except ValueError as exc:
            need(str(exc)=="not coprime","control")
        else:
            raise ValueError("repeated factor accepted")
    return dict(local_steps=tests,unit_checks=units,repeated_rejected=len(primes),
                norms=[p.norm() for p in primes])


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = audit()
    path = Path("composition.json")
    if sys.argv[1:]:
        need(data==json.loads(path.read_bytes()),"matrix drift")
    else:
        with path.open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print(data)

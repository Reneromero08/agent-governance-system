"""Rational sign certification and unrestricted sibling redesign checks.

FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_beech.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim
"""
from fractions import Fraction as F
from math import isqrt
from functools import lru_cache


@lru_cache(None)
def param(bank):
    if bank in ('dev','adam'):
        b = F(1,2)
        r = F(7,8) if bank=='dev' else F(999,1000)
        c = F(99999,100000)
        def factor(i):
            return (1-b)**2*(1-r**i)/((1-r)*(1-b**i)**2)
        return b,r,c*c*factor(3),factor(4)
    assert bank in ('rms','adagrad')
    return F(0),F(99,100) if bank=='rms' else F(1),F(1),F(1)


@lru_cache(None)
def bracket(m):
    # Bound 2^(m/64), including negative exponents.
    n,h = divmod(m,64)
    grid = 1<<100
    x = (1<<h)*grid**64
    for _ in range(6):
        x = isqrt(x)
    assert x**64<=(1<<h)*grid**64<(x+1)**64
    unit = F(2)**n/grid
    return x*unit,(x+int(h>0))*unit


@lru_cache(None)
def cut(bank,w):
    a,d = w
    b,r,A,B = param(bank)
    assert a>0 and b*a+d<0
    # D2 = r*D1+d^2. Positive output iff B*(b*a+d)^2*D1>A*a^2*D2.
    linear = B*(b*a+d)**2-A*a*a*r
    assert linear>0
    R = (A*a*a*d*d/linear-a*a)/(r*(r+b*b))
    assert R>0
    return R


@lru_cache(None)
def bit(bank,w,m):
    if len(w)==1:
        return int(w[0]<0)
    a,d = w
    b,r,A,B = param(bank)
    def test(t):
        v = r*(r+b*b)*t+a*a
        z = B*(b*a+d)**2*v-A*a*a*(r*v+d*d)
        if a>0:
            return int(b*a+d<0 and z>0)
        return int(b*a+d<=0 or z<0)
    lo,hi = bracket(m)
    assert test(lo)==test(hi)
    return test(lo)


def answer(bank,w,j,t):
    m = 2*(j-t)
    assert int(m)==m
    return bit(bank,tuple(w),int(m))


def check(o):
    for e in o['log']:
        ys = [answer(o['bank'],e['w'],j,t) for j,t in zip(o['j'],e['t'],strict=True)]
        assert ys==e['y']


def analysis(o,rule):
    bank,w = o['bank'],tuple(rule['word'])
    js = o['target']['j']
    n = len(js)
    tape = o['trace']['tape']
    R = cut(bank,w)
    # The analytic controller sets s/pulse=sqrt(R) at the requested boundary.
    # Then the same squared comparison is positive exactly for j>boundary.
    assert R>0 and js==list(range(1-n,n,2))
    sweep = [sum(j>p for p in range(2-n,n,2)) for j in js]
    assert sweep==list(range(n))
    direct = []
    for j in js:
        lo,hi = -n,n
        while hi-lo>2:
            p = (lo+hi)//2
            if j>p:
                lo = p
            else:
                hi = p
        direct.append((lo+hi)//2)
    assert direct==js
    fixed = {tuple(answer(bank,w,j,row['settings'][0]) for row in tape) for j in js}
    # All singleton pulses have the same sign across every j.
    assert all(len({answer(bank,[g],j,0) for j in js})==1 for g in w)
    codes = [0]*n
    balanced,blocked = [],[]
    for depth,row in enumerate(tape):
        groups = {}
        for i,code in enumerate(codes):
            groups.setdefault(code,[]).append(i)
        split = killed = 0
        for code,I in groups.items():
            assert len({row['settings'][i] for i in I})==1
            count = sum(row['bits'][i] for i in I)
            split += int(2*count==len(I))
            if depth and (code^1) in groups:
                other = row['settings'][groups[code^1][0]]
                # Even an optimal fresh decoder cannot split this prefix enough.
                ones = sum(answer(bank,w,js[i],other) for i in I)
                killed += int(max(ones,len(I)-ones)>2**(len(tape)-depth-1))
        balanced.append(split)
        blocked.append(killed)
        codes = [2*x+y for x,y in zip(codes,row['bits'],strict=True)]
    return dict(root_squared=str(R),classes=len(set(codes)),balanced=balanced,
                blocked=blocked,fixed=len(fixed),direct=len(direct),sweep=len(sweep))

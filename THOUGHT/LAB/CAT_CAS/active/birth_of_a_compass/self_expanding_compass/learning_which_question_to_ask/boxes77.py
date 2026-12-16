"""Build two anonymous interval banks from pinned signed samples with integer bounds.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B waves77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/"automorphic_instruments"/"one_digit"
PINS = {
    "taps":"69050e6a107eb69f44816f0e72085410fadfc7ba296685f43cb4d3ffbfc26742",
    "design":"eaa6034ce75916dcef9ad379dcabd64002cb0b94dcf01999af75bb7c12dde64a",
    "extend":"6633f683226422677bdcaf03c07ba5253c1c9bf40ae588146e6142b702f26d4f",
    "grade":"c7020907000b4a8c6f5ab068efda2c8b5bbe24d20c96bcdb19f017acc7a879f8"}
T = 10**12
PREC = 10**22
SCALE = 10**26
ERROR = 24*T//1000
ETA = SCALE//500000


def read(name):
    raw = (SOURCE/(name+"275.json")).read_bytes()
    assert sha256(raw).hexdigest()==PINS[name]
    return json.loads(raw)


def bracket(a,b):
    # ln(a/b) on [1,2]. The odd series after 26 terms has error
    # at most 2*(1/3)^53 / (53*(1-1/9)), below one unit of PREC.
    assert b<=a<=2*b and 18*PREC<8*53*3**53
    x,y = a-b,a+b
    u,v = x,y
    lo = 0
    for k in range(1,53,2):
        lo += (2*PREC*u)//(k*v)
        u *= x*x
        v *= y*y
    return lo,lo+27


LN2 = bracket(2,1)


def logged(f):
    a,b = f.numerator,f.denominator
    k = a.bit_length()-b.bit_length()
    if k>=0:
        b <<= k
    else:
        a <<= -k
    if a<b:
        a *= 2
        k -= 1
    l,h = bracket(a,b)
    i,j = LN2 if k>=0 else LN2[::-1]
    return ((l+i*k)*T//PREC,-((-(h+j*k)*T)//PREC))


def bounds(u,v,r):
    assert min(abs(u+v),abs(u-v))>2*r
    # Fractional linear in each variable without a pole or sign change.
    corners = [Fraction(abs(x+y),abs(x-y)) for x,y in product((u-r,u+r),(v-r,v+r))]
    return logged(min(corners))[0],logged(max(corners))[1]


def banks():
    data = read("taps")
    grade = read("grade")
    assert (data["scale"],grade["input_error"],grade["log_error"]*2,grade["ticks"])==(
        SCALE,ETA,ERROR,T)
    raw = data["single"]
    slots = read("design")["pairs"]+read("extend")["patch"]
    assert len(raw)==76 and len(slots)==8 and len(set(sum(slots,[])))==16
    sensors = sorted(set(sum(slots,[])))
    base = [{i:z[i] for i in sensors} for z in raw]
    worlds = base+[{i:x[i]+y[i] for i in sensors} for x,y in combinations(base,2)]
    assert len(worlds)==2926
    a,b,c,d = [np.empty((len(worlds),8),dtype=np.int64) for _ in range(4)]
    for i,w in enumerate(worlds):
        for j,(s,t) in enumerate(slots):
            x,y = bounds(w[s],w[t],ETA+2)
            z,v = bounds(w[s],w[t],2)
            # Outer envelope covers any admitted ordinary error.
            # Core is available at nominal taps even after rounding.
            a[i,j],b[i,j] = x-ERROR,y+ERROR
            c[i,j],d[i,j] = v-ERROR,z+ERROR
            assert a[i,j]<=c[i,j]<=d[i,j]<=b[i,j]
    return {"outer":(a,b),"core":(c,d)}

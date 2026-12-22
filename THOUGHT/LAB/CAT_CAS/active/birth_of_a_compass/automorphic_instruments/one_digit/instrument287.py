"""One reply per test. The policy only gets an anonymous visible context.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from itertools import combinations
from math import log2

from design282 import check
from verify280 import PR, S, panel, coefficient

ACTIONS = ((0,0),(1,1),(2,2),*combinations(range(3),2))
Q = 100*S
PAD = Q//10000
SPLITS = (range(38), range(38,57), range(57,76))


def archive():
    rows = panel()
    def read(pair, z):
        a, b = (coefficient(z, rows[k][1]) for k in pair)
        lo, hi = ((99*u+v)*S for u,v in zip(a,b,strict=True))
        check(lo.denominator == hi.denominator == 1, "scale")
        return int(lo)-PAD, int(hi)+PAD
    return read


def context(read, pair):
    return [read(pair,p) for p in PR]


def query(read, pair, index):
    i,j = ACTIONS[index]
    return [read(pair, PR[i]*q) for q in (PR[j],PR[j].conjugate())]


def product(boxes, index):
    i,j = ACTIONS[index]
    corners = [a*b for a in boxes[i] for b in boxes[j]]
    if i == j and boxes[i][0] <= 0 <= boxes[i][1]:
        corners.append(0)
    return min(corners), max(corners)


def verify(boxes, index, reply):
    """Numerators in units 1/(2 Q^2). Zero inside is always abstention."""
    i,j = ACTIONS[index]
    low, high = product(boxes,index)
    (a,b),(c,d) = reply
    delta = Q if i == j else 0
    lo = (a+c+delta)*Q - 2*high
    hi = (b+d+delta)*Q - 2*low
    check(lo <= hi and (i != j or hi >= 0), "inconsistent variance")
    return (lo,hi), int(lo > 0 or hi < 0)


def tokens(boxes, index):
    """No mixture identity, labels, individual source means or hidden widths."""
    i,j = ACTIONS[index]
    x = [round((l+h)/(2*Q),4) for l,h in boxes]
    e = [round(log2((h-l)/Q)/16,2) for l,h in boxes]
    def prime(k):
        p = PR[k]
        return [1.,p.real/5,p.imag/5,k/3,e[k],x[k]/3,abs(x[k])/3,float(i==j)/2]
    return [prime(i),prime(j),[i/3,j/3,float(i==j)/2,abs(x[i])/3,
            abs(x[j])/3,e[i],e[j],max(map(abs,x))/3]]


def simple(boxes):
    def width(k):
        l,h = product(boxes,k)
        return h-l
    return dict(width=min(range(6),key=width),
                magnitude=max(range(3),key=lambda i:abs(sum(boxes[i]))))

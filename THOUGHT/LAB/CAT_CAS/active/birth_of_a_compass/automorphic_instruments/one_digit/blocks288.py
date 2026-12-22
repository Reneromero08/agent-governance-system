"""Shared decision rule and Primon sensor. The chooser sees no hidden target.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from collections import Counter
from fractions import Fraction
from math import log2, tanh
from pathlib import Path

from design282 import check
from instrument287 import ACTIONS, PAD, Q, context, product, query, verify

PLAN = Path(__file__).resolve().parents[5]/"_research/gates/primon-invariant/002.plan.json"
PANELS = ((range(19),range(19,38)), (range(38,47),range(57,66)), (range(47,57),range(66,76)))
TESTS = range(6)


def families(panel):
    x,y = panel
    for left,right in ((x,y),(y,x)):
        for a in left:
            yield a,tuple(right)


def measured(read,pair,k):
    d,_ = verify(context(read,pair),k,query(read,pair,k))
    return int(d[0]>0)-int(d[1]<0)


def public(read,levels):
    # Repeating the same source gives its own coefficient with the common pad.
    return {a:context(read,(a,a)) for a in levels}


def describe(x,y,k):
    """No product measurements here. Approximate D from the mean contrast.

    Use the directional radius of the visible mean-product interval plus
    nominal padding. A ratio > 1 predicts exclusion for a precise product.
    """
    i,j = ACTIONS[k]
    z = [[(99*l+h)//100 for l,h in zip(a,b,strict=True)]
         for a,b in zip(x,y,strict=True)]
    def diff(t):
        return sum(x[t])-sum(y[t])
    num = 99*diff(i)*diff(j)
    sign = int(num>0)-int(num<0)
    lo,hi = product(z,k)
    mid4 = sum(z[i])*sum(z[j])
    error = 4*hi-mid4 if num>=0 else mid4-4*lo
    ratio = Fraction(abs(num),10000*(error+4*Q*PAD))
    def site(t):
        def width(u):
            return log2((u[1]-u[0])/Q)/16
        return [1.,t/3,width(x[t]),width(y[t]),abs(sum(z[t]))/(6*Q),
                abs(diff(t))/(8*Q),width(z[t]),float(i==j)/2]
    # Bound the phase so large margins do not wrap around to near zero.
    margin = tanh(log2(1e-9+float(ratio))/4)
    tokens = [site(i),site(j),[i/3,j/3,sign/3,float(i==j)/2,
              margin/2,log2((error+4*Q*PAD)/(4*Q*Q))/24,
              abs(diff(i))/(8*Q),abs(diff(j))/(8*Q)]]
    return sign,ratio,tokens


def collisions(letters):
    return sum(n*(n-1) for n in Counter(letters).values())


def choose(rows,opening):
    """Minimize ordered indistinguishable pairs, using a single common action."""
    return min((collisions(row[k] for row in rows),k) for k in TESTS if k!=opening)[1]

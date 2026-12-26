"""A symbolic inverse for odd projections of integral binary forms representing 1.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: a stream of odd normalized coefficients, starts at 1.
VERIFICATION INPUTS: separate sheared-form enumerator in check_inverse.py.
"""
from math import isqrt


def family(odd_stream):
    """The source must belong to the stated class. Never exhaust a height prior.

    Return (first excess, hypotheses, query, predicted replies) or None
    if the prefix is insufficient. The hypothesis (b,c) denotes x^2+bxy+cy^2.
    """
    m = None
    for j, a in enumerate(odd_stream):
        n = 2*j + 1
        if type(a) is not int or a < 0:
            raise ValueError("expected nonnegative integral counts")
        delta = a - int(isqrt(n)**2 == n)
        if n == 1 and a != 1 or delta < 0:
            raise ValueError("invalid reduced shell")
        if m is None:
            if delta:
                m, e = n, delta
            continue
        if (e,delta) == (1,0):
            if m == 3:
                return m, ((1,1),(0,3)), 4, (1,3)
            if m % 8 == 7:
                c = (m+1)//4
                s = int(isqrt(c)**2 == c)
                return m, ((1,c),(0,m)), c, (s+2,s)
            return m, ((0,m),), None, ()
        if (e,delta) == (2,0):
            if m == 5:
                return m, ((0,1),(0,4)), 2, (1,0)
            return m, ((0,m-1),), None, ()
        if (e,delta) == (2,2):
            return m, ((1,m),), None, ()
        raise ValueError("impossible first two excesses")
    return None

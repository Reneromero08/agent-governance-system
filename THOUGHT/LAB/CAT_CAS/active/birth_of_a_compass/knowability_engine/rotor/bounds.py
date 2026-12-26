"""Rational majorants for the continuum and the convex-hull obstruction.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from math import factorial


def bounds():
    # Bound e by its Taylor sum through 10 and a geometric remainder.
    e = sum(Q(1, factorial(k)) for k in range(11))
    E = e + Q(12, 11*factorial(11))
    a, b = Q(1, 20), Q(19, 20)
    # 11/8 < c=(5-sqrt(5))/2 < 3/2, sqrt(2) > 1.41.
    # cos(3pi/8) < .385, sin(3pi/8) > .92.
    noise, ex, ey = Q(1, 2**25), Q(1, 1000), Q(11, 100000)
    tail_x = Q(385, 1000)*e**-6 + e**-16/(1-e**-14)
    tail_y = e**-24/(1-e**-18)
    err = ey+2*b*ex+ex**2
    gap = min(a*a-a**4, b*b-b**4)
    lo, hi = Q(498, 1000), Q(502, 1000)
    chord = ((b-lo)*a**4 + (lo-a)*b**4)/(b-a)
    tests = [
        2**2 < 5 < Q(9, 4)**2,
        Q(141, 100)**2 < 2,
        (2-Q(141, 100))/4 < Q(385, 1000)**2,
        (2+Q(141, 100))/4 > Q(92, 100)**2,
        tail_x+E**2*noise < ex,
        (tail_y+E**8*noise)/Q(92, 100) < ey,
        err < gap,
        # a^(3/2)*(1-sqrt(a)) is unimodal. Bound both endpoints.
        Q(1, 5)**2 < a < Q(1, 4)**2,
        Q(9, 10)**2 < b < Q(39, 40)**2,
        min(a*Q(1, 5)*Q(3, 4), b*Q(9, 10)*Q(1, 40)) > gap,
        hi**11 < Q(39, 100)**8,
        chord > Q(40, 100),
        ex**2+ey**2 < Q(2, 1000)**2,
        e**-200/(1-e**-600) < noise,
    ]
    if not all(tests):
        raise ArithmeticError([j for j, passed in enumerate(tests) if not passed])
    return {"rational_checks": len(tests), "min_ideal_gap": str(gap),
            "defect_error_bound": str(err), "remaining_margin": str(gap-err)}


if __name__ == "__main__":
    print(bounds())

"""Independent algebra for the noise and single-quadrature obstructions.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from sympy import symbols, diff, cancel


def verify():
    u, x = symbols("u x")
    a, b = 1-x*u+u**2, 1-x*u+2*u**2
    f, g = 1/a, b/a
    lf, lg = (cancel(u*diff(v, u)/v) for v in (f, g))
    w = lambda z: (1-u**2)*z/u - 2*u
    bracket = 3*x-(8+2*x**2)*u+7*x*u**2-4*u**3
    residuals = [g-f+lf, lg-lf-u*(4*u-x)/b, lg-(2-x*u)*u**2/(a*b),
                 w(lg)-u**2*bracket/(a*b)]
    for j in (-2, 2):
        residuals.append(w(lf.subs(x, j))-j)
    if any(cancel(t) != 0 for t in residuals):
        raise ArithmeticError("rational function mismatch")
    r = Q(1, 8192)
    # Trig bounds for beta in (2*pi/7, pi/3) and |sin(2 beta)|.
    conditions = [
        Q(314, 100)*2/7 > Q(89, 100),
        Q(89, 100)-Q(89, 100)**3/6 > Q(3, 4),
        Q(3, 4)*Q(1001, 1000)**2 < 1,
        1+Q(1, 2**12)+Q(1, 11*2**11) < Q(1001, 1000),
        1-2*r-2*r*r > Q(999, 1000),
        Q(3, 4) < Q(999, 1000)**2,
        2*r+4*r*r+3*r**3+2*r**4 < 3*r,
        10*r+7*r*r+4*r**3 < 11*r,
        20*r/(1-3*r) < 21*r < Q(9, 4),
        r*r*(3+21*r) < 2,
    ]
    if not all(conditions):
        raise ArithmeticError("majorant")
    print(len(residuals), "symbolic identities and", len(conditions), "rational bounds")


if __name__ == "__main__":
    verify()

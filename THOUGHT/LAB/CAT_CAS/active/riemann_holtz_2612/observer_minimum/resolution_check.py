"""Exact checks for the observer bounds. No time-grid interpolation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B resolution_check.py
"""
from fractions import Fraction as F
from math import factorial, prod
import sympy as sp


def exact_witness(m, t, degree=22):
    """Trace the endpoint and X-word coefficient of each derivative, trial 004."""
    axes = (sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]),
            sp.diag(1, -1))
    d = 2**m
    norm = sum(F(1, a) for a in range(1, m+1))
    b = sp.eye(3*d)
    for axis in range(3):
        gen = sp.zeros(3)
        j, k = (axis+1)%3, (axis+2)%3
        gen[j, k], gen[k, j] = sp.I, -sp.I
        for a in range(m):
            factor = F(1, 2*(a+1))/norm
            b += factor*sp.kronecker_product(gen, sp.eye(2**a), axes[axis],
                                             sp.eye(2**(m-1-a)))
    r = m+2
    eta2 = F(1, 2*r) if m%2 else (F(1, r-1)+F(1, r+1))/4
    power = sp.eye(3*d)
    # X on all marked sites complements the bit string.
    y = (2-m%2)*d
    gap_times_eta = F(0)
    for p in range(degree+1):
        trace = sum(power[2*d+j, y+d-1-j] for j in range(d))
        coeff = F(-sp.im((-sp.I)**p*trace))/(3*d)
        gap_times_eta += 2*coeff*t**p/factorial(p)
        power = b*power
    # The two spin-one matrix elements each have spectral radius at most 2.
    tail = 2*(2*t)**(degree+1)/factorial(degree+1)
    return gap_times_eta**2/eta2, tail


def main():
    assert __debug__
    for m, t, bound in [(1, F(1, 2), F(233, 1000)), (2, F(1, 2), F(13, 1000)),
                         (2, F(2), F(239, 1000))]:
        square, tail = exact_witness(m, t)
        assert square > (bound+tail)**2
        print('m', m, 't', t, 'gap above', float(bound))
    assert F(3, 8)**2/2 + F(11, 8)*F(1, 50) < F(1, 10)
    # Rational error certificate valid throughout [1.4, 1.7].
    assert 1-F(1, 5)**2/2 == F(98, 100)
    assert 1-F(2, 5)**2/2 == F(92, 100)
    max_t = F(17, 10)
    projection = F(2, 100)
    rounding = max_t/100
    leakage = max_t**2/4*(F(1, 3)+F(1, 200))
    rare = F(8, 399)
    total = projection+rounding+leakage+rare
    gap = F(2, 3)*F(98, 100)*F(192, 100)-2*total
    assert gap > F(65, 100)
    print('Uniform gap lower bound', gap, float(gap))
    for d in (1, 2, 6, 16, 32):
        for i in range(1, d+1):
            ratio = prod(F(j*j, abs(j*j-i*i)) for j in range(1, d+1) if i != j)
            assert ratio == F(2*factorial(d)**2, factorial(d+i)*factorial(d-i)) <= 2


if __name__ == '__main__':
    main()

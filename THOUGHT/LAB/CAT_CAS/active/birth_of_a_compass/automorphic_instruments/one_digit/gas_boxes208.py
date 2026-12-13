"""Enclose finite Euler products and their phase factors with integer endpoints and exact remainder bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_gap208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial, isqrt

from band208 import require

SCALE = 10**30
LOG_TERMS, SERIES, SQUARES = 40, 16, 9
ZERO = (0, 0)
ONE = ((SCALE, SCALE), ZERO)
SITES = ((5, 0), (7, 0), (9, 0), *((5, t) for t in (1, 5, 20, 50, 100)))


def units(a, b):
    """Return an outward enclosure of rationals a..b with implicit denominator SCALE."""
    require(a <= b, "Inverted interval")
    return (a.numerator*SCALE//a.denominator, -((-b.numerator*SCALE)//b.denominator))


def add(x, y):
    return x[0]+y[0], x[1]+y[1]


def sub(x, y):
    return x[0]-y[1], x[1]-y[0]


def mul(x, y):
    products = [a*b for a in x for b in y]
    return min(products)//SCALE, -((-max(products))//SCALE)


def times(z, w):
    a, b = z
    x, y = w
    return sub(mul(a, x), mul(b, y)), add(mul(a, y), mul(b, x))


def delta(z, w):
    return sub(z[0], w[0]), sub(z[1], w[1])


def square_bounds(z):
    # Common denominator SCALE**2. Handle rectangles crossing an axis.
    near = sum(max(0, a, -b)**2 for a, b in z)
    far = sum(max(abs(a), abs(b))**2 for a, b in z)
    return near, far


@lru_cache(maxsize=None)
def small_log(v):
    # log v = 2 atanh(z), 0 <= z <= 1/3. Bound the positive tail geometrically.
    require(1 <= v <= 2, "Log reduction")
    z = (v-1)/(v+1)
    lo = 2*sum(z**(2*j+1)/(2*j+1) for j in range(LOG_TERMS))
    power = 2*LOG_TERMS+1
    return lo, lo+2*z**power/(power*(1-z*z))


def log_bounds(p):
    k = p.bit_length()-1
    base, extra = small_log(Q(2)), small_log(Q(p, 2**k))
    return tuple(k*x+y for x, y in zip(base, extra, strict=True))


def phase(p, t):
    if not t:
        return ONE
    lo, hi = units(*(v*t/2**SQUARES for v in log_bounds(p)))
    require(0 <= lo <= hi <= SCALE, "Angle reduction")
    x, uncertainty = Q(lo, SCALE), Q(hi-lo, SCALE)

    def trig(parity):
        # Alternating series at the lower endpoint. Both derivatives have
        # magnitude at most one, so the input width also bounds its effect.
        s = sum((-1)**j*x**(2*j+parity)/factorial(2*j+parity) for j in range(SERIES))
        power = 2*SERIES+parity
        error = x**power/factorial(power)+uncertainty
        return units(s-error, s+error)

    value = trig(0), sub(ZERO, trig(1))
    for _ in range(SQUARES):
        value = times(value, value)
    return value


@lru_cache(maxsize=None)
def power_box(p, site):
    twice_sigma, t = site
    require(type(p) is int and p >= 2 and site in SITES, "Unregistered power")
    # floor(SCALE / sqrt(p**twice_sigma)) by an integer square root.
    a = isqrt(SCALE**2//p**twice_sigma)
    return tuple(mul((a, a+1), component) for component in phase(p, t))


def factor(p, box, site):
    z = power_box(p, site)
    f = delta(ONE, delta(times((box, ZERO), z), times(z, z)))
    require(square_bounds(f)[0] > 0, "Possible pole")
    return f


def enclose(primes, cells):
    products = [ONE]*len(SITES)
    for p, interval in zip(primes, cells, strict=True):
        for j, site in enumerate(SITES):
            products[j] = times(products[j], factor(p, interval, site))
    require(all(square_bounds(d)[0] > 0 for d in products), "Product may contain zero")
    return products


def compare(base, d, reference):
    rd = times(d, reference)
    lo, hi = square_bounds(delta(base, rd))
    low, high = square_bounds(rd)
    require(0 < low <= high and 0 <= lo <= hi, "Bad denominator or distance")
    state = "excluded" if 10**10*lo >= high else "inside" if 10**10*hi < low else "open"
    # These integers suffice to check the final decision without floating point.
    return dict(state=state, distance2=[lo, hi], denominator2=[low, high])

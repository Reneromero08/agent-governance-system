"""Count sign changes only on cells where the curvature budget proves sufficiency.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_guard.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction
from math import factorial, gcd

from guardbase import require

T = 1 << 46                  # time ticks per unit
S = 1 << 48                  # value units per stored coefficient unit
END = 12*T
H = T//2
FACT = factorial(191)
COEFFICIENTS = [(-1)**j*(FACT//factorial(2*j+1)) for j in range(96)]


def ceil_div(a, b):
    return -(-a//b)


class Sine:
    """Enclose 2^52 S F(t) by integer endpoints. Input b is already quantized."""
    def __init__(self, b):
        require(len(b) == 1025 and b[0] == 0 and all(type(z) is int and abs(z) <= 2**52
                                                      for z in b), "Sine packet")
        self.cache = {0: (0, 0)}
        self.error = ceil_div(sum(map(abs, b))*S*45**192, factorial(192))
        # Exact moments of integer j. The common argument is 15*t/4096.
        self.poly = []
        moments = [j*v for j, v in enumerate(b)]
        for k in COEFFICIENTS:
            self.poly.append(k*sum(moments))
            moments = [j*j*v for j, v in enumerate(moments)]
        self.m2, self.m4 = [ceil_div(S*sum(abs(v)*(15*j)**n for j, v in enumerate(b)), 4096**n)
                            for n in (2, 4)]

    def __call__(self, tick):
        require(type(tick) is int and 0 <= tick <= END, "Time outside Taylor bound")
        if tick not in self.cache:
            g = gcd(T, tick)
            num, shift = 15*(tick//g), 12+(T//g).bit_length()-1
            square = num*num
            value = self.poly[-1]
            for j, coef in enumerate(reversed(self.poly[:-1]), 1):
                value = value*square + (coef << (2*shift*j))
            floor = (S*num*value)//(FACT << (191*shift))
            self.cache[tick] = (floor-self.error, floor+1+self.error)
        return self.cache[tick]


def sign(interval):
    lo, hi = interval
    return int(lo > 0)-int(hi < 0)


def margin(interval):
    return max(0, interval[0], -interval[1])


def safe(a, b, m, width):
    """sqrt(a)+sqrt(b) > sqrt(m/2)*width/T, without rounding."""
    scale = 2*T*T
    excess = m*width*width-scale*(a+b)
    return excess < 0 or excess**2 < 4*a*b*scale**2


def second(left, mid, right, width, m4):
    # width is one step. The two one-sided third derivatives cancel.
    lo = left[0]-2*mid[1]+right[0]
    hi = left[1]-2*mid[0]+right[1]
    return (ceil_div(max(abs(lo), abs(hi))*T*T, width*width)
            + ceil_div(m4*width*width, 12*T*T))


def scan(wave, local):
    """Every leaf has a known count or an explicit uncertainty flag."""
    values = {t: wave(t) for t in range(0, END+1, H)}
    bounds = {0: 0, END: wave.m2}
    for t in range(H, END, H):
        bounds[t] = min(wave.m2, second(values[t-H], values[t], values[t+H], H, wave.m4))
    leaves = []

    def visit(l, r, depth):
        w, left, right = r-l, values[l], values[r]
        a, b = margin(left), margin(right)
        m = wave.m2
        if local:
            m = min(m, max(bounds[l], bounds[r])+ceil_div(wave.m4*w*w, 8*T*T))
        if b == 0 or (l and a == 0):
            verdict = -1
        elif safe(a, b, m, w):
            verdict = int(l > 0 and sign(left) != sign(right))
        elif depth >= 18:
            verdict = -1
        else:
            mid = (l+r)//2
            values[mid] = wave(mid)
            bounds[mid] = min(wave.m2, second(left, values[mid], right, w//2, wave.m4))
            visit(l, mid, depth+1)
            visit(mid, r, depth+1)
            return
        leaves.append([l, r, verdict, a, b, m])

    for left in range(0, END, H):
        visit(left, left+H, 0)
    gaps = sum(v < 0 for _, _, v, *_ in leaves)
    count = None if gaps else sum(v for _, _, v, *_ in leaves)
    coarse = sum(sign(values[t])*sign(values[t+H]) < 0 for t in range(H, END, H))
    return dict(samples=len(values)-1, coarse=coarse, count=count, unresolved=gaps, leaves=leaves)


def refine(wave, leaf):
    lo, hi, v = leaf[:3]
    require(v == 1 and sign(wave(lo))*sign(wave(hi)) == -1, "Invalid bracket")
    evaluations = 0
    while hi-lo > 1:
        if (hi-lo)*10**11 <= T:
            a, b = (round(Fraction(t*10**9, T)) for t in (lo, hi))
            if a == b:
                return dict(root=a/10**9, bracket=[lo, hi], evaluations=evaluations)
        m = (lo+hi)//2
        s = sign(wave(m))
        evaluations += 1
        if not s:
            break
        if s == sign(wave(lo)):
            lo = m
        else:
            hi = m
    return dict(root=None, bracket=[lo, hi], evaluations=evaluations)


def isolate(wave, report, n):
    require(n in (3, 4), "Forecast order")
    out = []
    if report["unresolved"] == 0:
        for leaf in report["leaves"]:
            if leaf[2] == 1:
                found = refine(wave, leaf)
                if found["root"] is None:
                    return dict(roots=[], resolved=out, failed=found)
                out.append(found)
                if len(out) == n:
                    break
    return dict(roots=[x["root"] for x in out], resolved=out)

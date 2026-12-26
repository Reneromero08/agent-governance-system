"""Independent right Dirichlet and left theta-integral sources for E9.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from functools import lru_cache
from math import gcd, isqrt
import sys
from flint import arb as R, ctx
from design import HERE, check, forms, count

ctx.prec = 288
ctx.threads = 1
sys.path.insert(0, str(HERE.parent/"companion"))
sys.path.insert(0, str(HERE.parent/"epstein"))
from derive import reduce_form
from panel import catos, derivative, invert

TOP = 8192
HEAT = 1024
HALF = R(1)/2


def lines(form, p):
    a, b, c = form
    index = [(a, b*p, c*p*p)]
    index += [(a*p*p, (2*a*i+b)*p, a*i*i+b*i+c) for i in range(p)]
    return sorted(reduce_form(*(s//p for s in u)) for u in index if gcd(*u) == p)


def phases(d, p, q, h):
    # Reconstruct the folded cycle from actual index-p sublattices.
    fs = forms(d)
    chain = [fs[0]]
    while len(chain) < len(fs):
        step = set(lines(chain[-1], p))-set(chain)
        check(len(step) == 1, (d, "chain"))
        chain.append(step.pop())
    check(set(chain) == set(fs) and len(fs)*2-1 == h, "cycle")
    def node(i):
        return chain[min(i % h, (-i) % h)]
    for r, step in ((p, 1), (q, 2)):
        for k, f in enumerate(chain):
            check(lines(f, r) == sorted([node(k-step), node(k+step)]), (d, r, k))
    return chain


def cosine(h, j):
    return 2*(2*R.pi()*j/h).cos()


def brute(form):
    # Direct box enumeration, independent of solving the discriminant for x.
    a, b, c = form
    d = 4*a*c-b*b
    row = [0]*(HEAT+1)
    for y in range(isqrt(4*a*HEAT//d)+1):
        bound = isqrt(4*c*HEAT//d)
        for x in range(-bound if y else 1, bound+1):
            j = a*x*x + b*x*y + c*y*y
            if j <= HEAT:
                row[j] += 1
    return row


@lru_cache(None)
def heat_kernel(d, j):
    # Integrate the split heat trace at s=1/2-j, before target correction.
    s = HALF-j
    alpha = 2*R.pi()/R(d).sqrt()
    kernel = []
    for k in range(1, HEAT+1):
        z = k*alpha
        kernel.append(z**(-s)*z.gamma_upper(s)+z**(s-1)*z.gamma_upper(1-s))
    check((HEAT+1)*alpha > 2*j, "heat cutoff")
    tail = 4*(-(HEAT+1)*alpha).exp()/(alpha*(1-(-alpha).exp()))
    return kernel, R(0, tail.upper()), alpha**s/s.gamma()


def source(d, tag, t, h, p, q, m, n, mode=1):
    chain = phases(d, p, q, h)
    coeff = [R(1)]+[cosine(h, mode*k) for k in range(1, len(chain))]
    check(0 in sum(coeff), "nontrivial character required")
    box = [brute(g) for g in chain]
    local = [R(0)]
    spatial = []
    for k in range(1, TOP+1):
        row = [count(f, k) for f in chain]
        local.append(sum(a*c for a, c in zip(row, coeff)))
        if k <= HEAT:
            other = [r[k] for r in box]
            check(row == other, (d, k))
            spatial.append(sum(a*c for a, c in zip(other, coeff)))
    for k, val in ((1, 1), (2, cosine(h, mode*tag) if tag else 0),
                   (p, cosine(h, mode)), (q, cosine(h, mode*2))):
        check(0 in local[k]-val, (d, k, "phase"))
    right, mirrors, raw, gaps = [], [], [], []
    for j in (m, n):
        total = sum(a/(R(k).sqrt()*k**j) for k, a in enumerate(local[1:], 1))
        right.append(total+R(0, (R(TOP)**(2-j)/(j-2)).upper()))
        kernel, tail, unit = heat_kernel(d, j)
        left = (sum(a*v for a, v in zip(spatial, kernel))+tail)*unit
        raw.append(left)
        correction = (4*R.pi()**2/t)**j*(HALF-j).gamma()/(HALF+j).gamma()
        mirrors.append(left*correction)
        delta = mirrors[-1]/(R(d)/t)**j-right[-1]
        check(0 in delta and abs(delta) < R("1e-23"), (d, j, delta))
        gaps.append(float(abs(delta).upper()))
    # Exact full primitive restriction by the index-line multiplier.
    children = [right[0]*(1+R(k)**(-2*m)-local[k]*R(k)**(-m-HALF)) for k in (p, q)]
    return dict(d=d, packet=right+mirrors, a2=local[2], raw=raw, children=children,
                crosscheck=gaps, rows=len(chain))


def cat_check(fields):
    oracle = catos(511)
    out = {}
    for d in fields:
        odds = range(1, 512, 2)
        alt = invert(derivative(oracle, d), odds)
        check(alt == [count((1, 0, d), j) for j in odds], "rectangular oracle")
        first = next((j for j, a in zip(odds, alt) if count(forms(d)[0], j) != a), None)
        c = (d+1)//4
        check(first == (c if c%2 and c <= 511 else None), "odd window")
        out[str(d)] = dict(first_visible_gap=first, first_off_axis=c)
    return out

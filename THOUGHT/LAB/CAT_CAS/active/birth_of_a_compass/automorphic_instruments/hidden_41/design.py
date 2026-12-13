"""Direct reflection equations and a placement rule independent of their RHS.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit41.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from itertools import combinations
from math import log, pi

import numpy as np
from base41 import P, require

Q = (41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89)
STEPS = tuple(range(-10, 7))
LAST = 96
THETA = 1.535
T = np.arange(7*192+1)/192
DECAY = np.cos(THETA)*np.cosh(T)
SHIFT = np.sin(THETA)*np.sinh(T)


def factor(prefix):
    """Columns of known coefficients, omitted responses, and known gradients."""
    v = np.asarray(prefix, float)
    require(v.shape == (len(P),) and np.isfinite(v).all(), "Twelve finite weights")
    weights = np.zeros((LAST, 1+len(Q)))
    gradients = np.zeros((LAST, len(P)))
    for n in range(1, LAST+1):
        rest, prod = n, 1.
        grad = np.zeros(len(P))
        for j, (p, x) in enumerate(zip(P, v, strict=True)):
            if rest % p:
                continue
            old, cur, d0, d1 = 0., 1., 0., 0.
            while rest % p == 0:
                rest //= p
                old, cur, d0, d1 = cur, x*cur-old, d1, cur+x*d1-d0
            grad *= cur
            grad[j] = prod*d1
            prod *= cur
        weights[n-1, (1, *Q).index(rest)] = prod
        if rest == 1:
            gradients[n-1] = grad
    return weights, gradients


def kernel(u, r):
    """Both heights and fixed-height r derivatives, scaled by exp(theta*r)."""
    y = np.exp(np.r_[u, -u])
    n = np.arange(1, LAST+1)
    args = (2*pi*np.outer(y, n)).ravel()
    values, deriv = np.empty_like(args), np.empty_like(args)
    for start in range(0, len(args), 256):
        block = slice(start, start+256)
        z = args[block, None]
        env = np.exp(-z*DECAY)
        env[:, [0, -1]] *= .5
        phase = r*T-z*SHIFT
        values[block] = np.sum(env*np.cos(phase), axis=1)
        deriv[block] = -(env*np.sin(phase))@T
    scale = y[:, None]**1.5*n/192
    return (values.reshape(scale.shape)*scale, deriv.reshape(scale.shape)*scale)


def both(h):
    a, b = np.split(h, 2)
    return a+b


def measure(prefix, r):
    coeff, grad = factor(prefix)
    u = log(2*pi*41/r)+np.array(STEPS)/100
    k, derivative = kernel(u, r)
    even = both(k)
    response = even@coeff
    dr = both(derivative)@coeff[:, :3]
    omitted = 2*np.abs(response[:, 3:]).sum(axis=1)
    rounding = .5e-6*np.abs(even@grad).sum(axis=1)
    radius = 5e-6*(np.abs(dr)@[1., 2., 2.])
    floor = 1e-8*(1+both(np.abs(k*coeff[:, 0]).sum(axis=1)))
    budget = omitted+rounding+radius+floor
    return np.column_stack((u, response[:, 1:3], budget, -response[:, 0],
                            omitted, rounding, radius, floor))


def choose(a, b, h):
    """Rank only by the response columns and putative budgets."""
    require(len(a) == len(b) == len(h) == len(STEPS) and min(h) > 0, "Sites")
    pairs = {}
    for i, j in combinations(range(len(a)), 2):
        det = a[i]*b[j]-a[j]*b[i]
        if det:
            rx = (h[i]*abs(b[j])+h[j]*abs(b[i]))/abs(det)
            rz = (h[i]*abs(a[j])+h[j]*abs(a[i]))/abs(det)
            pairs[i, j] = (rx, rz, det)
    singles = [((h[i]+2*abs(b[i]))/abs(v), i) for i, v in enumerate(a) if v]
    locations = dict(turn=(10,), inward=(8,), best=(min(singles)[1],) if singles else (),
                     fixed=(8, 10), primary=(), joint=(), maxdet=())
    if pairs:
        locations.update(primary=min(pairs, key=lambda p: pairs[p][0]),
                         joint=min(pairs, key=lambda p: max(pairs[p][:2])),
                         maxdet=min(pairs, key=lambda p: -abs(pairs[p][2])))
    return locations, pairs


def solve(sites):
    a, b, h, y = sites[:, 1:5].T
    locations, pairs = choose(a, b, h)
    estimates = {"zero": dict(sites=[], raw=[0., 0.])}
    for name, pair in locations.items():
        out = dict(sites=list(pair), raw=None)
        if len(pair) == 1 and a[pair[0]]:
            i = pair[0]
            out.update(raw=[y[i]/a[i], 0.])
        if pair in pairs:
            i, j = pair
            rx, rz, det = pairs[pair]
            out.update(raw=[(y[i]*b[j]-y[j]*b[i])/det, (a[i]*y[j]-a[j]*y[i])/det],
                       radii=[rx, rz])
        estimates[name] = out
    xz, _, rank, _ = np.linalg.lstsq(sites[:, 1:3], y, rcond=None)
    estimates["all"] = dict(sites=list(range(len(a))), raw=xz.tolist() if rank == 2 else None)
    return estimates


def point(estimate):
    values = estimate["raw"]
    return None if values is None else np.clip(values, -2., 2.).tolist()

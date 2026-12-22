"""Adaptive one-bit calibration for a phase-compensated model.

FRAME: readout
OFF-FRAME: sparse phase changes in isolated Eigen Buddy R3 models with a one-bit projection monitor
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_kestrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover a measurement from an ambiguity and transport a later adapter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated maintenance interface and compensated model copies, no production edits
"""
from cmath import phase, exp
from functools import lru_cache
from itertools import combinations
from math import ceil, cos, pi, sqrt, tau
from random import Random

import numpy as np

PORTS = tuple(range(1, 32))
MONITOR = 1e-7
ROUTES = ('prefix', 'reverse', 'sample', 'recursive', 'axis')
ARMS = ('live', 'direct', 'freeze', 'algebra') + tuple(
    route+'_'+code for route in ROUTES for code in ('variable', 'fixed', 'hybrid'))


def separator(mid, radius):
    # Propose using witness differences. Each nonzero residual has length
    # at least one and phase in mid+pi +/- (radius + pi/3).
    mesh = np.linspace(-1., 1., 17)
    reference = np.exp(1j*(mid+mesh*radius))
    shifts = np.exp(1j*(pi+mesh*2*pi/3))
    residuals = np.outer(reference, shifts-1).ravel()
    candidates = residuals/abs(residuals)
    span = np.abs(np.angle(-candidates*exp(-1j*mid)))+radius+pi/3
    bounds = np.cos(np.minimum(span, pi))/sqrt(31**2+31)
    j = int(bounds.argmax())
    # A negative cosine only rules out this certificate.
    return dict(angle=phase(candidates[j]), feasible=bool(bounds[j] > MONITOR+1e-9),
                cosine_test=float(bounds[j]), proposals=len(candidates))


def calibrate(read, j, short, reference=None, discover=False):
    if not short or reference is None:
        start, width = 0., tau
    else:
        center, err = reference
        start, width = center+pi/3-err, 4*pi/3+2*err
    n = 2*ceil(width/.00398) if short else 4096
    a, b = 0, n
    history = []
    while b-a > 1:
        m = (a+b)//2
        if read((j,), start+width*m/n+pi/2, False):
            a = m
        else:
            b = m
        mid = start+width*(a+b)/(2*n)
        radius = width*(b-a)/(2*n)+2e-7
        if discover:
            history.append(separator(mid, radius))
    return (mid, radius), history


@lru_cache(maxsize=4)
def universe(k):
    subsets = tuple(combinations(PORTS, k))
    a = np.zeros((32, len(subsets)), dtype=np.uint8)
    for i, js in enumerate(subsets):
        a[list(js), i] = 1
    return subsets, [int.from_bytes(np.packbits(r, bitorder='little'), 'little') for r in a]


def candidates(free, old, route, rng):
    ordered = free[::-1] if route == 'reverse' else free
    prefixes = [set(ordered[:i]) for i in range(1, len(ordered)+1)]
    yield from prefixes
    if route == 'compose':
        for used in old:
            for s in (set(free)&set(used), set(free)-set(used)):
                for p in prefixes:
                    yield p|s
                    yield p&s
                    yield p-s
                    yield s-p
    if route == 'sample':
        for i in range(128):
            yield set(rng.sample(free, 1+i%len(free)))
    for j in free:
        yield {j}


def split(k, route, test):
    table, bits = universe(k)
    alive = (1 << len(table))-1
    log, old = [], []
    rng = Random(23)

    def hits(js):
        result = 0
        for j in js:
            result |= bits[j]
        return result & alive

    def ask(js, count):
        nonlocal alive
        matched = hits(js)
        size = alive.bit_count()
        if not matched or matched == alive:
            return bool(matched)
        yes = test(js)
        alive = matched if yes else alive ^ matched
        log.append(dict(before=size, after=alive.bit_count(), pool=list(js),
                        candidates=count, yes=yes))
        old.append(js)
        return yes

    def descend(js):
        if alive.bit_count() > 1 and ask(js, 1) and len(js) > 1:
            descend(js[:len(js)//2])
            descend(js[len(js)//2:])

    if route == 'recursive':
        descend(PORTS)
    else:
        while (n := alive.bit_count()) > 1:
            freq = {j:(bits[j]&alive).bit_count() for j in PORTS}
            free = sorted((j for j in PORTS if 0 < freq[j] < n), key=lambda j:(-freq[j], j))
            best = (n, 0, ())
            seen = set()
            for group in candidates(free, old, route, rng):
                js = tuple(sorted(group))
                if not js or js in seen:
                    continue
                seen.add(js)
                score = abs(n-2*hits(js).bit_count())
                best = min(best, (score, len(js), js))
                if score == 0:
                    break
            assert best[0] < n
            ask(best[2], len(seen))
    assert alive.bit_count() == 1
    return table[alive.bit_length()-1], log


def run(k, arm, read):
    compose = arm in ('live', 'algebra', 'freeze')
    route, code = ('compose', 'variable') if compose else (
        ('direct', 'fixed') if arm == 'direct' else arm.split('_'))
    ref, fit = calibrate(read, 0, code == 'variable', discover=arm in ('live', 'freeze'))
    first = next((i for i,f in enumerate(fit) if f['feasible']), None)
    if route == 'direct' or (fit and first is None):
        active, log = PORTS, []
    else:
        angle = ref[0]+pi if not fit else fit[first if arm == 'freeze' else -1]['angle']

        def test(js):
            directions = (0., pi, pi/2, -pi/2) if route == 'axis' else (angle,)
            return any(read(js, direction, True) for direction in directions)
        active, log = split(k, route, test)
    angles = [ref[0]]*32
    for j in active:
        estimate, _ = calibrate(read, j, code != 'fixed', ref)
        angles[j] = estimate[0]
    return dict(angles=angles, fit=fit, first=None if first is None else first+1,
                support=list(active), log=log)

"""Propose transport patterns and synthesize one-bit checks from failure witnesses.

FRAME: readout
OFF-FRAME: compensated Eigen Buddy R3 frames and a one-bit scalar patch comparator
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_heron.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn a measured coordinate into a universal test of proposed transfers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated frame changes on isolated models and a supplied experiment language
"""
from itertools import combinations, permutations
from math import cos, pi, sqrt, tau
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

EPS = .001
D = EPS*EPS/2
T = 1e-7
PAD = 2e-7
ARMS = ('live','algebra','balanced','prefix','parity','axis','direct')


def corners(w, n, c):
    # Adversary chooses a good point with lowest score and a bad point
    # with highest score, independently across the projection intervals.
    good = np.where(w >= 0, c, 1.)
    upper = np.ones(len(w))
    lower = np.full(len(w), -1.)
    lower[n:] = c
    bad = np.where(w >= 0, upper, lower)
    i = int(w[:n].argmin())
    if w[i] > 0:
        bad[i] -= D
    return good, bad


def margin(w, n, c):
    scale = np.linalg.norm(w)
    if not scale:
        return -1.
    good, bad = corners(w, n, c)
    return float(min(good@(w/scale)-T, T-bad@(w/scale)))


def synthesize(n, depth):
    dim = n+int(depth > 0)
    c = cos(pi/2**depth+PAD) if depth else 1.
    # Start with the prediction and one boundary violation per target.
    signed = [(1., np.ones(dim))]
    for j in range(n):
        x = np.ones(dim)
        x[j] -= D
        signed.append((-1., x))
    scale = 1.
    trace = []
    for _ in range(80):
        # Scale the small margin into LP units. No sign or sum constraint.
        a = np.array([np.r_[-s*x*1e4, 1.] for s,x in signed])
        b = np.array([-s*scale*T*1e4 for s,_ in signed])
        result = linprog(np.r_[np.zeros(dim), -1.], A_ub=a, b_ub=b,
                         bounds=[(-1.,1.)]*dim+[(None,None)], method='highs-ds',
                         options=dict(primal_feasibility_tolerance=1e-10,
                                      dual_feasibility_tolerance=1e-10))
        if not result.success:
            trace.append(dict(status=int(result.status)))
            break
        w = result.x[:-1]
        actual = margin(w,n,c)
        trace.append(dict(rows=len(signed), objective=float(-result.fun/1e4),
                          margin=actual, assumed_norm=float(scale)))
        if actual > 1e-10:
            return dict(row=w.tolist(), trace=trace, margin=actual)
        good, bad = corners(w,n,c)
        added = False
        for s,x in ((1.,good),(-1.,bad)):
            if not any(s == t and np.array_equal(x,y) for t,y in signed):
                signed.append((s,x.copy()))
                added = True
        length = np.linalg.norm(w)
        if not length or (not added and (result.fun >= 0 or abs(length-scale) < 1e-12)):
            break
        scale = length
    return dict(row=None, trace=trace)


@lru_cache(maxsize=None)
def fit(n, depth):
    return synthesize(n, depth)


def analytic(n, depth):
    c = cos(pi/2**depth+PAD)
    # Solve for bias magnitude by monotone bisection of midpoint score.
    lo, hi = 0., n+1.
    for _ in range(60):
        b = (lo+hi)/2
        if ((1+c)*(n-b)-D)/2 > T*sqrt(n+b*b):
            lo = b
        else:
            hi = b
    w = np.r_[np.ones(n), -b]
    g = margin(w,n,c)
    return dict(row=w.tolist() if g > 1e-10 else None, margin=g)


def library(z):
    return np.array([np.ones(z.shape[1]), *z,
                     *(z[i]*z[j] for i,j in combinations(range(len(z)), 2)),
                     *(z[i]*z[j].conj() for i,j in permutations(range(len(z)), 2))])


def read_angle(j, read, limit, stop=None):
    lo, hi = 0., tau
    for depth in range(1, limit+1):
        mid = (lo+hi)/2
        above = read('angle', [j], [np.exp(1j*(mid+pi/2))])
        if above:
            lo = mid
        else:
            hi = mid
        if stop is not None and stop(depth):
            break
    return (lo+hi)/2, depth


def split(points, js, ordered):
    # Each response is constant between successive angular events.
    best = None
    edge = np.arccos(T)
    for j in js:
        values = np.angle(points[:,j])
        boundaries = np.sort(np.r_[values-edge,values+edge] % tau)
        tests = (boundaries+np.r_[boundaries[1:],boundaries[0]+tau])/2
        offsets = np.cos(tests[:,None]-values)-T
        yes = offsets > 0
        gain = np.minimum(yes.sum(axis=1),(~yes).sum(axis=1))
        score = int(gain.max())
        if score == 0:
            continue
        safety = np.where(gain == score, abs(offsets).min(axis=1), -1.)
        t = int(safety.argmax())
        key = score, float(safety[t]), -j
        if best is None or key > best[0]:
            best = key, j, float(tests[t]), yes[t]
        if ordered:
            break
    return best


def forecast(bank, pilot, angle, js, ordered, read):
    fields = bank*(np.exp(1j*angle)/bank[:,pilot,None])
    indices = np.arange(len(fields))
    clues = []
    for _ in range(12):
        if len(indices) <= 1:
            break
        choice = split(fields[indices],js,ordered)
        if choice is None:
            break
        _, j, theta, pred = choice
        answer = read('forecast', [j], [np.exp(1j*theta)])
        indices = indices[pred == answer]
        clues.append((j, theta, answer))
    if len(indices) > 1:
        def error(i):
            return sum(max(0., (1-2*int(y))*((fields[i,j]*np.exp(-1j*t)).real-T))
                       for j,t,y in clues)
        i = min(indices, key=error)
    else:
        i = indices[0]
    center = fields[i]/abs(fields[i])
    return center, int(i)


def operate(z, mode, read):
    d = z.shape[1]
    angles = np.zeros(d)
    stats = dict(checks=[], pilots=[])

    def direct(indices):
        for j in indices:
            angles[j] = read_angle(j, read, 12)[0]
    if mode == 'direct':
        direct(range(d))
        return dict(angles=angles.tolist(), **stats)

    bank = library(z)
    def quality(j):
        return np.mean(1-abs((bank/bank[:,j,None]).mean(axis=0)))
    live = mode in ('live','algebra')
    p = max(range(d), key=quality) if live else 0
    rest = [j for j in range(d) if j != p]

    def stop(depth):
        answer = fit(len(rest),depth)
        stats['pilots'].append([depth,answer['row'] is not None])
        return answer['row'] is not None

    if live:
        assert fit(d,0)['row'] is None
        angle, depth = read_angle(p,read,17,stop)
        if not stats['pilots'][-1][1]:
            angles[p] = angle
            direct(rest)
            return dict(angles=angles.tolist(), **stats)
    else:
        angle, depth = read_angle(p,read,15)
    centers, index = forecast(bank,p,angle,rest,mode == 'prefix',read)
    angles[p] = angle
    stats.update(pilot=p, depth=depth, hypothesis=index, forecast=np.angle(centers).tolist())

    def repair(js, parent):
        n = len(js)
        at = len(stats['checks'])
        event = dict(parent=parent, group=js)
        stats['checks'].append(event)
        block = js+[p]
        if mode == 'axis':
            weights = np.r_[np.ones(n), -n]*centers[block]
            answers = [read('axis',block,weights*rot) for rot in (1.,-1.,1j,-1j)]
            bound = sqrt(2*sqrt(2)*T*sqrt(n+n*n))+pi/2**depth+PAD
            success = not any(answers) and bound <= EPS
            event['bound'] = bound
        else:
            rule = fit(n,depth) if mode == 'live' else analytic(n,depth)
            if rule['row'] is None:
                event['fallback'] = True
                direct(js)
                return
            event['margin'] = rule['margin']
            success = read('test',block,np.array(rule['row'])*centers[block])
        event['pass'] = success
        if success:
            angles[js] = np.angle(centers[js])
        elif n == 1:
            direct(js)
        else:
            left, right = (js[::2],js[1::2]) if mode == 'parity' else (js[:n//2],js[n//2:])
            repair(left, at)
            repair(right, at)

    repair(rest, None)
    return dict(angles=angles.tolist(), **stats)

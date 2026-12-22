"""Fit a composition law and ask its own predictions for short measurement programs.

FRAME: readout
OFF-FRAME: learned measurement programs for changing inputs on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_sienna.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn model-generated observations into a physical experiment on a new context
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated rounding and Gaussian contexts with fixed weights, no deployment claim
"""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
import numpy as np
from scipy.linalg import eigvals, qr
from fresco import learn, center, lift, rank

ZERO = (0,)*8
LEVELS = range(1, 6)
METHODS = ('live', 'direct', 'fresh', 'pairs')
OPERATIONS = ('raw', 'max', 'product', 'difference', 'mean', 'sum')


def unit(axis, level):
    return ZERO[:axis]+(level,)+ZERO[axis+1:]


def patches(full):
    on = [i for i,x in enumerate(full) if x]
    return [tuple(x if i in keep else 0 for i,x in enumerate(full))
            for mask in range(2**len(on))
            for keep in [{j for k,j in enumerate(on) if mask & (1 << k)}]]


def moves(sites):
    for values in product(LEVELS, repeat=len(sites)):
        cmd = [0]*8
        for i,v in zip(sites, values, strict=True):
            cmd[i] = v
        yield tuple(cmd)


BASE = [unit(i,t) for i in range(1,8) for t in LEVELS]
ROWS = [ZERO]+[BASE[i] for i in np.random.default_rng(4501).permutation(len(BASE))]
INDEX = {cmd:i for i,cmd in enumerate(ROWS)}


class Book:
    def __init__(self, read, limit):
        self.read, self.limit = read, limit
        self.data, self.attempts = {}, []
        self.values = self.data

    def ask(self, cmd):
        if cmd not in self.data:
            assert len(self.data) < self.limit and all(0 <= t < 6 for t in cmd)
            self.data[cmd] = float(self.read(cmd))
        return self.data[cmd]

    def log(self):
        return [[list(x), y] for x,y in self.data.items()]

    def table(self, ii, jj):
        return np.array([[self.ask((int(j),)+ROWS[i][1:]) for j in jj] for i in ii])

    def pilot(self, n, m):
        return self.table(range(n), range(m))


def invert(z, a):
    return np.sqrt(np.maximum(z+(a/2)**2, 0.))-a/2


def features(x, degree):
    terms = [np.ones(len(x)), *x.T]
    if degree == 2:
        terms += [x[:, i]*x[:, j] for i,j in combinations_with_replacement(range(x.shape[1]), 2)]
    return np.column_stack(terms)


def decode(z, a, r, degree=None):
    y = lift(z, a)
    _, _, vt = np.linalg.svd(center(y), full_matrices=False)
    u = center(y)@vt[:r].T
    coord = np.vstack([np.zeros(r), u/np.linalg.norm(u, axis=0)])
    fits = []
    for d in ([1,2] if degree is None else [degree]):
        f = features(coord, d)
        norm = np.linalg.norm(f, axis=0)
        weights = np.linalg.lstsq(f/norm, y, rcond=1e-11)[0]/norm[:, None]
        err = float(np.max(abs(f@weights-y))/np.max(abs(y)))
        fits.append([d, err])
        if err < 1e-7:
            break
    return dict(z=z, coord=coord, a=a, degree=d, weights=weights, fits=fits)


def predict(model, commands, op):
    z, coord = model['z'], model['coord']
    if op == 'raw':
        return np.array([z[0,0]+sum(z[0,t]-z[0,0] if i == 0 else z[INDEX[unit(i,t)],0]-z[0,0]
                                     for i,t in enumerate(x) if t) for x in commands])
    def compose(x):
        ids = [INDEX[unit(i,t)] for i,t in enumerate(x) if i and t]
        v = coord[ids[0] if ids else 0]
        for j in ids[1:]:
            w = coord[j]
            if op == 'sum':
                v = v+w
            elif op == 'mean':
                v = (v+w)/2
            elif op == 'difference':
                v = v-w
            elif op == 'product':
                v = v*w
            else:
                assert op == 'max'
                v = np.maximum(v,w)
        return v
    f = features(np.array([compose(x) for x in commands]), model['degree'])
    result = (f@model['weights'])[np.arange(len(commands)), [x[0] for x in commands]]
    return invert(result, model['a'])


def choose(book, model):
    options = sorted(x for pair in combinations(range(1,8), 2) for x in moves(pair))
    predicted = np.array([predict(model, options, op) for op in OPERATIONS])
    remaining, attempts = list(range(len(OPERATIONS))), []
    for _ in range(8):
        if len(remaining) < 2:
            break
        delta = np.ptp(predicted[remaining], axis=0)
        k = int(np.argmax([v if x not in book.data else -1 for v,x in zip(delta, options, strict=True)]))
        y = book.ask(options[k])
        remaining = [j for j in remaining if abs(predicted[j,k]-y) <= 1e-7*np.max(abs(model['z']))]
        attempts.append(dict(command=list(options[k]), estimates=predicted[:,k].tolist(),
                             survivors=[OPERATIONS[j] for j in remaining]))
    return (OPERATIONS[remaining[0]] if remaining else None), attempts


def synthesize(model, op):
    rng = np.random.default_rng(4502)
    attempts = []
    for k in range(1,5):
        if k == 1:
            full = [unit(i,t) for i in range(8) for t in LEVELS]
        else:
            full = []
            while len(full) < 96:
                x = np.zeros(8, dtype=int)
                x[np.sort(rng.choice(8, size=k, replace=False))] = rng.integers(1,6,size=k)
                if tuple(x.tolist()) not in full:
                    full.append(tuple(x.tolist()))
        inputs = [x for f in full for x in patches(f)]
        raw = predict(model, inputs, op).reshape(len(full), -1)
        z = lift(raw, model['a'])
        _, s, v = np.linalg.svd(z, full_matrices=False)
        dim = int(sum(s <= 1e-9*s[0]))
        attempts.append(dict(order=k, nullity=dim, singular=s.tolist(), count=len(full)))
        if dim != 1 or abs(v[-1,-1]) < 1e-9:
            continue
        rule = [float(Fraction(float(c)).limit_denominator(128)) for c in v[-1]/v[-1,-1]]
        err = float(max(abs(z@rule))/np.max(abs(z)))
        attempts[-1].update(weights=rule, error=err)
        if all(rule) and err < 1e-7:
            return rule, attempts
    return None, attempts


def design(model, op, rule, cols):
    k = len(rule).bit_length()-1
    guaranteed = set((j,)+x[1:] for x in ROWS for j in [0]+cols)
    def legal(x):
        return sum(t not in guaranteed for t in patches(x)) <= 2
    full = sorted(x for js in combinations(range(1,8),k-1) for x in moves((0,)+js)
                  if x[0] in cols and legal(x))
    if not full:
        return None
    raw = predict(model, [x for f in full for x in patches(f)], op).reshape(len(full),-1)
    strength = abs(raw@rule)
    n = int(np.argmax(strength))
    return dict(command=list(full[n]), strength=float(strength[n]), candidates=len(full))


def pivots(a, r):
    return (qr(a, mode='economic', pivoting=True)[2][:r]+1).tolist()


def train(book, live):
    z = book.pilot(36,6)
    _, a, r = learn(book)
    plan = dict(coefficient=a, rank=r, attempts=book.attempts, success=False)
    if a is None or not 1 <= r <= 5:
        return plan
    model = decode(z, a, r)
    cols = pivots(center(lift(z,a)),r)
    plan.update(cols=cols, degree=model['degree'], fits=model['fits'])
    if live:
        op, comparison = choose(book, model)
        plan.update(op=op, comparison=comparison)
        if op is None:
            return plan
        rule, trials = synthesize(model, op)
        plan.update(rule=rule, trials=trials)
        if rule is None:
            return plan
        patch = design(model, op, rule, cols)
        plan['measured_patches'] = sum(all(t in book.data for t in patches(x))
                                       for x in book.data if sum(bool(j) for j in x) == len(rule).bit_length()-1)
    else:
        plan.update(op='sum', rule=alternating())
        patch = dict(command=[cols[0],1,1,0,0,0,0,0])
    plan.update(patch=patch, success=patch is not None)
    return plan


def alternating():
    return [float((-1)**(3-mask.bit_count())) for mask in range(8)]


def complete(book, cols, a, r, degree, fixed_rows=None):
    strip = book.table(range(36), [0]+cols)
    left = center(lift(strip, a))
    rows = pivots(left.T, r) if fixed_rows is None else fixed_rows
    across = book.table([0]+rows, range(6))
    right = center(lift(across,a))
    all_values = left@np.linalg.pinv(right[:,np.array(cols)-1],rcond=1e-10)@right
    y = lift(strip[:, :1],a)+lift(across[:1,:],a)-lift(strip[0,0],a)
    y[1:,1:] += all_values
    z = invert(y,a)
    for i,x in enumerate(ROWS):
        for j in range(6):
            key = (j,)+x[1:]
            if key in book.data:
                z[i,j] = book.data[key]
    return rows, decode(z, a, r, degree)


def transfer(book, plan, variant='live', fixed_rows=None):
    if not plan['success']:
        return None, dict(failure='no synthesis')
    cols = plan['cols']
    book.table(range(36), [0]+cols)
    book.table([0], range(6))
    raw = np.array([book.ask(x) for x in patches(plan['patch']['command'])])
    rule = np.array(alternating() if variant == 'direct_rule' else plan['rule'])
    denom = float(raw@rule)
    if variant == 'stale':
        a = plan['coefficient']
    elif len(raw) != len(rule) or denom == 0:
        return None, dict(failure='degenerate patch')
    else:
        a = -float((raw*raw)@rule)/denom
    if not np.isfinite(a) or a <= 0:
        return None, dict(failure='nonpositive calibration')
    rows, model = complete(book, cols, a, plan['rank'], plan['degree'], fixed_rows)
    return model, dict(coefficient=a, rows=rows, denominator=denom, fits=model['fits'])


def fresh(book):
    for n,m in [(5,5),(8,6)]:
        z = book.pilot(n,m)
        scale = np.max(abs(z))
        x = z/scale
        u, v = center(x), center(x*x)
        candidates = []
        for w in eigvals(-v[:m-1],u[:m-1]):
            if not np.isfinite(w) or abs(w.imag) > 1e-7 or w.real+2*x.min() <= 0:
                continue
            matrix = v+w.real*u
            r = rank(matrix)
            if r and r <= m-1-(2 if n == 5 else 1):
                s = np.linalg.svd(matrix, compute_uv=False)
                candidates.append((r, s[-1]/s[0], float(w.real*scale)))
        if candidates:
            r, _, a = min(candidates)
            cols = pivots(center(lift(z,a)),r)
            rows, model = complete(book, cols, a, r, None)
            return model, dict(coefficient=a, rank=r, rows=rows, cols=cols, fits=model['fits'])
    return None, dict(failure='no pencil root')


def pairs(book):
    book.ask(ZERO)
    for i in range(8):
        for j in LEVELS:
            book.ask(unit(i,j))
    for pair in list(combinations(range(8),2))[:9]:
        for x in moves(pair):
            book.ask(x)


def simple(data, commands, corrections):
    out = []
    z = data[ZERO]
    for cmd in commands:
        items = [unit(i,t) for i,t in enumerate(cmd) if t]
        y = z+sum(data[t]-z for t in items)
        if corrections:
            for u,v in combinations(items,2):
                x = tuple(a+b for a,b in zip(u,v,strict=True))
                if x in data:
                    y += data[x]-data[u]-data[v]+z
        out.append(data.get(cmd,y))
    return np.array(out)

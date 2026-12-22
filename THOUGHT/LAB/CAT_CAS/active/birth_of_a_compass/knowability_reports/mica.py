"""Construct an instrument using only previous cancellation trials and observed vectors.

FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_mica.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark
"""
from fractions import Fraction
from itertools import combinations
import numpy as np


def stencil(law, points):
    # At (a,b)=(1,0), the angular tangent is (0,1).
    terms = [(float(Fraction(c)), indices) for c, indices in law['full']['best']['terms']]

    def evaluate(values, derivative):
        total = 0.
        for c, indices in terms:
            if derivative:
                for k, j in enumerate(indices):
                    if j == 1:
                        total += c*np.prod([values[i] for h, i in enumerate(indices) if h != k])
            else:
                total += c*np.prod([values[i] for i in indices])
        return total

    features = np.array([[evaluate([a, b, x, y], False) for a, b in
                         [(1, 0), (-1, 0), (0, 1), (0, -1)]] for x, y in points])
    target = np.array([evaluate([1, 0, x, y], True) for x, y in points])
    log = []
    for count in range(1, 5):
        for subset in combinations(range(4), count):
            cols = features[:, subset]
            fit = np.linalg.lstsq(cols, target, rcond=1e-10)[0]
            weights = [float(Fraction(float(c)).limit_denominator(128)) for c in fit]
            error = float(max(abs(cols@weights-target)/(1+abs(target))))
            log.append(dict(subset=list(subset), weights=weights, error=error))
            if error < 1e-8:
                assert count <= 2
                return log
    raise ValueError('no measurement recovers the derivative')


def directions(matrix):
    # Find sparse joint moves. Do not assume any block size, orientation or wiring.
    _, s, vh = np.linalg.svd(matrix, full_matrices=False)
    rank = int(sum(s > 1e-8*s[0]))
    null = vh[rank:]
    projector = null.T@null
    basis = []
    for _ in range(len(null)):
        rest = projector.copy()
        if basis:
            q = np.linalg.qr(np.array(basis).T)[0]
            rest -= q@q.T
        previous = len(basis)
        for rounded in (True, False):
            options = set()
            for col in rest.T:
                if max(abs(col)) < 1e-9:
                    continue
                v = col/max(abs(col))
                v = np.rint(v) if rounded else np.round(v, 10)
                support = np.flatnonzero(v)
                if support.size and np.linalg.norm(matrix@v) <= 1e-7*s[0]:
                    options.add(tuple((v*np.sign(v[support[0]])+0.).tolist()))
            for v in sorted(options, key=lambda x:(np.count_nonzero(x), np.flatnonzero(x)[0], x)):
                if np.linalg.matrix_rank(basis+[v], tol=1e-7) > len(basis):
                    basis.append(v)
                if len(basis) == len(null):
                    break
            if len(basis) > previous:
                break
        if len(basis) in (previous, len(null)):
            break
    return np.array(basis).reshape(-1, matrix.shape[1]), s.tolist(), rank


def fit_predictions(table, settings, additive):
    n = len(settings[0])
    center = table[(0,)*n]
    singles = np.array([[table[tuple(a if h == j else 0 for h in range(n))]-center
                         for a in range(4)] for j in range(n)])
    idx = np.arange(n)

    def simple(x):
        return center+singles[idx, x].sum(axis=0)

    def model(train, order):
        if order == 0:
            return simple
        diff = np.array([table[x]-simple(x) for x in train])
        if order == 1:
            offset = diff.mean(axis=0)
            return lambda x:simple(x)+offset
        # Inner product of indicators of identical nonzero pairs.
        ref = np.array(train)
        def kernel(x):
            matches = ((ref == np.asarray(x)) & (ref != 0)).sum(axis=1)
            return matches*(matches-1)//2
        gram = np.stack([kernel(x) for x in train])
        correction = np.linalg.pinv(gram, rcond=1e-10)@diff
        return lambda x:simple(x)+kernel(x)@correction

    losses = []
    for order in range(1 if additive else 3):
        pred = model(settings[:8], order)
        losses.append(float(sum(np.sum((table[x]-pred(x))**2) for x in settings[8:])))
    choice = next(i for i, v in enumerate(losses) if v <= min(losses)+1e-16)
    return model(settings, choice), choice, losses


def optimize(n, observe, seed, method, weight_error=None):
    table, scores = {}, {}
    meta = dict(predictions=0, weight_checks=0)

    def value(x):
        if x not in scores:
            if len(table) >= 64:
                return float('inf')
            table[x] = observe(x)
            scores[x] = float(np.sum(table[x]**2))
        return scores[x]

    def best():
        return min(scores, key=scores.get)

    def sweep(x, score, reverse=False):
        for j in (reversed(range(n)) if reverse else range(n)):
            x = min([x[:j]+(a,)+x[j+1:] for a in range(4)], key=score)
        return x

    def draw(rng):
        return tuple(rng.integers(0, 4, size=n).tolist())

    zero = (0,)*n
    value(zero)
    if not n or method == 'unchanged':
        return best(), scores, meta
    if method == 'random':
        rng = np.random.default_rng(seed+40000)
        while len(table) < min(64, 4**n):
            value(draw(rng))
    elif method == 'coordinate':
        while len(table) < 64:
            old = best()
            x = sweep(old, value)
            sweep(x, value, True)
            if old == best():
                break
    elif method == 'weights':
        def cost(x):
            meta['weight_checks'] += 1
            return weight_error(x)
        value(sweep(sweep(zero, cost), cost))
    else:
        independent = []
        for j in range(n):
            independent.append(min(range(4), key=lambda a:value(zero[:j]+(a,)+zero[j+1:])))
        if method == 'independent':
            value(tuple(independent))
        elif n >= 2 and 4**n-1-3*n >= 16:
            rng = np.random.default_rng(seed+30000)
            settings = []
            while len(settings) < 16:
                x = draw(rng)
                if x not in table:
                    settings.append(x)
                    value(x)
            pred, choice, losses = fit_predictions(table, settings, method == 'additive')
            meta.update(order=choice, losses=losses)
            def score(x):
                meta['predictions'] += 1
                return float(np.sum(pred(x)**2))
            proposals = {sweep(sweep(x, score), score) for x in table}-set(table)
            for x in sorted(proposals, key=lambda a:(score(a), a)):
                if len(table) == 64:
                    break
                value(x)
            if len(table) < 64:
                sweep(best(), value)
                sweep(best(), value, True)
    return best(), scores, meta

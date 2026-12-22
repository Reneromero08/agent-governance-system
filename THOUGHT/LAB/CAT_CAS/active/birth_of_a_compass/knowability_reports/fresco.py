"""Blind polynomial relation induction and budgeted cross experiments.

FRAME: readout
OFF-FRAME: offline choice among guarded four-bit edits on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_fresco.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discovered interventions to learn enough for decisions after disconnection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Gaussian contexts and simulated rounding, no trained performance claim
"""
import numpy as np
from scipy.linalg import eigvals, qr

SIZE, LIMIT = 32, 365
METHODS = ('live', 'add', 'raw', 'square', 'uncentered', 'pencil', 'early')


class Transcript:
    def __init__(self, query):
        self.query = query
        self.values = {}
        self.attempts = []

    def read(self, i, j):
        key = int(i), int(j)
        if key not in self.values:
            assert len(self.values) < LIMIT
            self.values[key] = float(self.query(*key))
        return self.values[key]

    def rect(self, rows, columns):
        return np.array([[self.read(i, j) for j in columns] for i in rows])

    def pilot(self, n, m):
        return self.rect(range(n), range(m))


def center(z):
    return z[1:, 1:]-z[1:, :1]-z[:1, 1:]+z[0, 0]


def rank(x, tol=1e-8):
    s = np.linalg.svd(x, compute_uv=False)
    return int(sum(s > tol*s[0]))


def lift(z, a):
    return z if a is None else z*(z+a)


def learn(book):
    for k in range(1, 6):
        z = book.pilot(k+1, k+1)
        r = rank(center(z), 1e-9)
        book.attempts.append(dict(columns=k, degree=1, rank=r, count=len(book.values)))
        if r < k:
            return z, None, r
        z = book.pilot(2*k+2, k+1)
        scale = float(np.max(abs(z)))
        x = z/scale
        terms = np.hstack([center(x), center(x*x)])
        _, s, vh = np.linalg.svd(terms, full_matrices=False)
        log = dict(columns=k, degree=2, relative=float(s[-1]/s[0]), count=len(book.values))
        book.attempts.append(log)
        if s[-1] > s[0]*1e-9:
            continue
        p, q = vh[-1].reshape(2, k)
        if np.linalg.norm(q) < 1e-9:
            continue
        alpha = float((p@q)/(q@q))
        log['separation'] = float(np.linalg.norm(p-alpha*q)/np.linalg.norm(vh[-1]))
        if log['separation'] > 1e-6 or alpha+2*x.min() <= 0:
            continue
        r = rank(center(lift(x, alpha)))
        log.update(rank=r, coefficient=alpha*scale)
        if r < k:
            return z, alpha*scale, r
    return z, None, rank(center(z))


def analytic(book, method):
    if method == 'add':
        return book.pilot(1, 1), None, 0
    sizes = {'pencil':(5, 8, 12), 'early':(4, 6, 8, 12)}.get(method, (5, 8))
    for n in sizes:
        z = book.pilot(n, n)
        scale = float(np.max(abs(z)))
        x = z/scale
        block = x if method == 'uncentered' else center(x*x if method == 'square' else x)
        r = rank(block)
        book.attempts.append(dict(size=n, rank=r))
        if r < len(block):
            break
        if method in ('pencil', 'early'):
            # Independent specialist. A low rank in the affine pencil gives a repeated root.
            candidates = []
            for root in eigvals(-center(x*x), block):
                a = float(root.real)
                if not np.isfinite(root) or abs(root.imag) > 1e-7 or a+2*x.min() <= 0:
                    continue
                trial = rank(center(lift(x, a)))
                if trial <= n-3:
                    candidates.append((trial, a*scale))
            if candidates:
                r, a = min(candidates)
                return z, a, r
    return z, (0. if method == 'square' else None), r


def cross(book, z, coefficient, r, centered=True):
    probe = lift(z, coefficient)
    if centered:
        probe = center(probe)
    left, right = [], []
    if r:
        left = (qr(probe.T, pivoting=True, mode='economic')[2][:r]+int(centered)).tolist()
        right = (qr(probe, pivoting=True, mode='economic')[2][:r]+int(centered)).tolist()
    anchors = [0] if centered else []
    while True:
        i, j = anchors+left, anchors+right
        required = {(p, q) for p in i for q in range(SIZE)} | {(p, q) for p in range(SIZE) for q in j}
        if len(required | set(book.values)) <= LIMIT:
            break
        left.pop()
        right.pop()
    for p, q in sorted(required):
        book.read(p, q)
    return left, right


def recover(values, left, right, coefficient, centered=True):
    x = np.zeros((SIZE, SIZE))
    for key, value in values.items():
        x[key] = value
    y = lift(x, coefficient)
    base = y[:, :1]+y[:1, :]-y[0, 0] if centered else np.zeros_like(y)
    residual = y-base
    out = base.copy()
    if left:
        block = residual[np.ix_(left, right)]
        out += residual[:, right]@np.linalg.pinv(block, rcond=1e-10)@residual[left, :]
    if coefficient is not None:
        half = coefficient/2
        out = np.sqrt(np.maximum(out+half**2, 0.))-half
        if coefficient == 0:
            sign = x[:, :1]+x[:1, :]-x[0, 0]
            out = np.copysign(out, sign)
    for key, value in values.items():
        out[key] = value
    assert np.isfinite(out).all()
    return out


def compile_map(query, method):
    book = Transcript(query)
    z, a, r = learn(book) if method == 'live' else analytic(book, method)
    centered = method != 'uncentered'
    i, j = cross(book, z, a, r, centered)
    estimate = recover(book.values, i, j, a, centered)
    history = [[p, q, value] for (p, q), value in book.values.items()]
    return dict(history=history, attempts=book.attempts, shape=list(z.shape),
                coefficient=a, left=i, right=j, estimated_rank=r), estimate

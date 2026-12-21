"""Grow a predictive realization by resolving errors in ordinary scalar returns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cuts.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, growing predictive rank from every cut of an internally detected error
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from itertools import product
from echo import ZERO as Z, ONE as O, Stop, dot, apply

LETTERS = '0123'


def unit(n, j):
    return tuple(O if i == j else Z for i in range(n))


def inverse(rows):
    n = len(rows)
    x = [list(r)+list(unit(n, j)) for j, r in enumerate(rows)]
    for j in range(n):
        p = next(k for k in range(j, n) if x[k][j])
        x[j], x[p] = x[p], x[j]
        x[j] = [v/x[j][j] for v in x[j]]
        for i in range(n):
            if i != j and x[i][j]:
                x[i] = [v-x[i][j]*b for v, b in zip(x[i], x[j])]
    return [r[n:] for r in x]


class Learner:
    def __init__(self):
        self.memory = []

    def encounter(self, lamp, goal, single=False, seed=None):
        job = Job(lamp, goal, tuple(self.memory), single)
        if seed is not None:
            job.ask(seed)
        job.run()
        for event in job.events:
            w = event['word']
            self.memory = [w]+[t for t in self.memory if t != w]
        return job


class Job:
    def __init__(self, lamp, goal, prior=(), single=False, old=None):
        self.lamp, self.goal, self.prior, self.single = lamp, goal, prior, single
        self.P = list(old['prep']) if old else ['']
        self.Q = list(old['tests']) if old else ['']
        self.cache = dict(old['cache']) if old else {}
        self.ops = 2*sum(map(len, self.cache))
        self.events, self.edges = [], {}
        self.bound = self.fits = self.cache_checks = self.bridge_checks = 0
        self.status = 'open'

    def ask(self, w):
        if w not in self.cache:
            if len(w) > 128 or len(self.cache) >= 25000 or self.ops+2*len(w) > 2000000:
                raise Stop('cap')
            self.cache[w] = self.lamp(w)
            self.ops += 2*len(w)
        return self.cache[w]

    def fit(self):
        self.H = [[self.ask(p+q) for p in self.P] for q in self.Q]
        self.inv = inverse(self.H)
        self.edges = {(j, a): apply(self.inv, [self.ask(p+a+q) for q in self.Q])
                      for j, p in enumerate(self.P) for a in LETTERS}
        self.steps = {a: list(zip(*(self.edges[j, a] for j in range(len(self.P)))))
                      for a in LETTERS}
        self.states = {(j, ''): unit(len(self.P), j) for j in range(len(self.P))}
        self.fits += 1
        self.bound = max(self.bound, len(self.P))
        if self.events:
            self.events[-1]['fit_reads'] = len(self.cache)
            self.events[-1]['fit_ops'] = self.ops

    def state(self, j, t):
        key = j, t
        if key not in self.states:
            self.states[key] = tuple(apply(self.steps[t[-1]], self.state(j, t[:-1])))
        return self.states[key]

    def predict(self, j, t, k):
        return dot(self.H[k], self.state(j, t))

    def discrepancy(self):
        for w, h in self.cache.items():
            self.cache_checks += 1
            value = self.predict(0, w, 0)
            if value != h:
                return w, h-value
        return None

    def pivot(self, j, a, suffix, paid):
        word = self.P[j]+a+suffix
        c = self.edges[j, a]
        if not paid and (word not in self.cache or any(p+suffix not in self.cache
                                                       for p in self.P)):
            return None
        d = self.ask(word)-sum((v*self.ask(p+suffix) for p, v in zip(self.P, c) if v), Z)
        if d:
            return (self.P[j]+a, suffix, d)
        return None

    def localize(self, j, t, k, delta):
        # Look for a complete, already observed border along a predicted path.
        tail = self.Q[k]
        for i, a in enumerate(t):
            for r, v in enumerate(self.state(j, t[:i])):
                if v:
                    pivot = self.pivot(r, a, t[i+1:]+tail, False)
                    if pivot:
                        return pivot, 'cached'
        # Replace increasingly long prefixes by predictions. Unequal endpoints
        # suffice for bisection, even if the values in between oscillate.
        def mixed(i):
            c = self.state(j, t[:i])
            return sum((v*self.ask(p+t[i:]+tail) for p, v in zip(self.P, c) if v), Z)
        lo, hi = 0, len(t)
        left, right = mixed(lo), mixed(hi)
        assert left-right == delta != Z
        while hi-lo > 1:
            mid = (lo+hi)//2
            value = mixed(mid)
            if value != left:
                hi, right = mid, value
            else:
                lo, left = mid, value
        for r, v in enumerate(self.state(j, t[:lo])):
            if v:
                pivot = self.pivot(r, t[lo], t[hi:]+tail, True)
                if pivot:
                    return pivot, 'bisected'
        raise AssertionError('unequal adjacent predictions require a pivot')

    def grow(self, origin, j, t, k, delta):
        start, ops = len(self.cache), self.ops
        if origin == 'shortest':
            cuts = range(1, 2 if self.single else len(t))
            additions = [(self.P[j]+t[:i], t[i:]+self.Q[k], delta) for i in cuts]
            method = 'triangle'
        else:
            addition, method = self.localize(j, t, k, delta)
            additions = [addition]
        assert additions
        self.events.append(dict(source=origin, method=method, word=t, outer=[j, k],
                                delta=str(delta), before=len(self.P), reads=start, ops=ops,
                                pivot_reads=len(self.cache), pivot_ops=self.ops,
                                cuts=[(p, q, str(d)) for p, q, d in additions]))
        for p, q, _ in additions:
            assert p not in self.P and q not in self.Q
            self.P.append(p)
            self.Q.append(q)

    def challenge(self, t, origin):
        for j, p in enumerate(self.P):
            for k, q in enumerate(self.Q):
                self.bridge_checks += 1
                delta = self.ask(p+t+q)-self.predict(j, t, k)
                if delta:
                    self.grow(origin, j, t, k, delta)
                    return True
        return False

    def run(self):
        try:
            assert self.ask('') == O
            while True:
                self.fit()
                conflict = self.discrepancy()
                if conflict:
                    self.grow('memory', 0, conflict[0], 0, conflict[1])
                    continue
                if self.goal is None:
                    self.status = 'consistent'
                    return
                if len(self.P) >= self.goal:
                    self.status = 'certified'
                    return
                if any(self.challenge(t, 'inherited') for t in self.prior):
                    continue
                n = len(self.P)
                for size in range(2, self.goal-n+2):
                    if any(self.challenge(''.join(w), 'shortest') for w in product(LETTERS, repeat=size)):
                        break
                    self.bound = max(self.bound, n+size-1)
                else:
                    self.status = 'certified'
                    return
        except Stop as exc:
            self.status = str(exc)

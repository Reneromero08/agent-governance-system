"""Adaptive product probes and exact reduction to a single ordinary counterexample.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_pulse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, designing interventions by constructing an undetected response
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from functools import lru_cache
from itertools import product
from random import Random

from cuts import Job, LETTERS, Stop, O, Z, apply, dot, unit
from sympy import QQ_I

I = QQ_I(0, 1)
ROOTS = {'+': O, '-': -O, 'i': I, 'j': -I}
FULL = tuple('+'+''.join(t) for t in product(ROOTS, repeat=3))
ONES = '++++'


@lru_cache(None)
def vector(s):
    return unit(4, int(s)) if len(s) == 1 else tuple(ROOTS[t] for t in s)


def invisible(rows):
    # Bilinear annihilator over the Gaussian rationals.
    basis = {}
    for s in rows:
        r = vector(s)
        for i, b in basis.items():
            if r[i]:
                r = tuple(x-r[i]*y for x, y in zip(r, b))
        i = next((j for j, x in enumerate(r) if x), None)
        if i is not None:
            basis[i] = tuple(x/r[i] for x in r)
            if len(basis) == 4:
                return None
    free = next(i for i in range(4) if i not in basis)
    x = list(unit(4, free))
    for i, b in reversed(basis.items()):
        x[i] = -dot(b, x)
    return tuple(x)


@lru_cache(None)
def eligible(x):
    return tuple(s for s in FULL if dot(x, vector(s)))


class Experiment(Job):
    def __init__(self, read, goal, prior, mode, rng):
        self.read = read
        super().__init__(lambda p: read(tuple(p)), goal, prior)
        self.rng, self.mode = rng, mode
        self.mixed = {}
        self.by_length = {}
        self.designs, self.errors = [], []
        self.skips = self.reuses = self.examined = 0

    def ask(self, word):
        if word not in self.cache:
            result = super().ask(word)
            self.by_length.setdefault(len(word), []).append(tuple(word))
            return result
        return self.cache[word]

    def measure(self, recipe):
        if all(len(x) == 1 for x in recipe):
            return self.ask(''.join(recipe))
        if recipe not in self.mixed:
            self.mixed[recipe] = self.read(recipe)
            self.by_length.setdefault(len(recipe), []).append(recipe)
        return self.mixed[recipe]

    def fit(self):
        super().fit()
        self.paths = {(): unit(len(self.P), 0)}
        self.sparse = {key: [(i, x) for i, x in enumerate(col) if x]
                       for key, col in self.edges.items()}

    def propagate(self, recipe):
        if recipe not in self.paths:
            v = self.propagate(recipe[:-1])
            out = [Z]*len(v)
            for a, scale in zip(LETTERS, vector(recipe[-1])):
                if not scale:
                    continue
                for j, value in enumerate(v):
                    if value:
                        z = value*scale
                        for i, b in self.sparse[j, a]:
                            out[i] += z*b
            self.paths[recipe] = tuple(out)
        return self.paths[recipe]

    def error(self, recipe):
        return self.measure(recipe)-dot(self.H[0], self.propagate(recipe))

    def design(self, k):
        past = self.by_length.get(k, [])
        if not past or self.mode == 'ones':
            return (ONES,)*k, None
        if self.mode == 'constant':
            return (self.rng.choice(FULL),)*k, None
        if self.mode == 'random':
            return tuple(self.rng.choice(FULL) for _ in range(k)), None
        witness = []
        for i in range(k):
            factor = invisible(sorted({p[i] for p in past[i::k]}))
            if factor is None:
                self.skips += 1
                return None, None
            witness.append(factor)
        return tuple(self.rng.choice(eligible(x)) for x in witness), witness

    def search(self):
        for turn in range(12):
            for k in range(2, self.goal+len(self.P)):
                recipe, witness = self.design(k)
                if recipe is None or recipe in self.mixed:
                    continue
                count = len(self.by_length.get(k, []))
                delta = self.error(recipe)
                self.designs.append(dict(turn=turn, rank=len(self.P), recipe=recipe,
                                         prior=count, witness=witness, delta=delta))
                if delta:
                    return recipe, delta, 'designed'
                self.examined += 1
        return None

    def isolate(self, recipe, delta, source):
        start = len(self.cache)+len(self.mixed)
        t, d = recipe, delta
        steps = []
        for i, s in enumerate(recipe):
            if len(s) == 1:
                continue
            coeff = vector(s)
            # Specializing the slot is linear, including the model subtraction.
            for j in range(4):
                u = t[:i]+(LETTERS[j],)+t[i+1:]
                x = self.error(u) if j < 3 else d/coeff[j]
                if x:
                    t, d = u, x
                    steps.append((i, j, str(d)))
                    break
        w = ''.join(t)
        assert d and self.ask(w)-self.predict(0, w, 0) == d
        self.errors.append(dict(rank=len(self.P), source=source, recipe=recipe,
                                delta=str(delta), word=w, steps=steps, at=start,
                                end=len(self.cache)+len(self.mixed)))
        return w, d

    def find(self):
        ordinary = self.discrepancy()
        if ordinary:
            return 'memory', ordinary
        for p in self.mixed:
            delta = self.error(p)
            if delta:
                self.reuses += 1
                return 'stored pulse', self.isolate(p, delta, 'stored pulse')
        if len(self.P) >= self.goal:
            return None
        for word in self.prior:
            d = self.ask(word)-self.predict(0, word, 0)
            if d:
                return 'inherited', (word, d)
        result = self.search()
        if result:
            return 'designed', self.isolate(*result)
        return None

    def run(self):
        try:
            while True:
                self.fit()
                found = self.find()
                if not found:
                    self.status = 'certified' if len(self.P) >= self.goal else 'unresolved'
                    return
                origin, (t, d) = found
                self.grow(origin, 0, t, 0, d)
        except Stop as exc:
            self.status = str(exc)


class Compass:
    def __init__(self):
        self.memory = []

    def encounter(self, read, goal, index, mode):
        job = Experiment(read, goal, tuple(self.memory), mode, Random(916309+index))
        job.run()
        for e in job.events:
            w = e['word']
            self.memory = [w]+[p for p in self.memory if p != w]
        return job

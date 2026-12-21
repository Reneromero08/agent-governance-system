"""Retain observed bilinear forms and synthesize a replacement meter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_adjoint.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning reproducible instruments from action identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from functools import lru_cache
from math import gcd
from sympy import QQ_I
from echo import Stop, flip
import interference as base

LETTERS = '0123'
Z, O = QQ_I.zero, QQ_I.one
Q = type(O.x)


def integer(x):
    # The plant alphabet has integral Gaussian entries.
    assert x == int(x)
    return int(x)


def advance(rows, columns):
    return tuple(tuple(integer(sum((row[k]*v for k, v in col if row[k]), Q(0)))
                       for col in columns) for row in rows)


def observe(model, rig):
    # All raw pair readings between basis preparations already occurred.
    p, cache = model['prep'], model['cache']
    c, a, b, r, _ = rig['settings']
    def length(x):
        return (cache[None, x]-c)/b

    def pair(x, y):
        d = cache[x, y]
        real = (d+cache[y, x]-2*c-(a+b)*(length(x)+length(y)))/(2*r)
        odd = d-cache[y, x]-(a-b)*(length(x)-length(y))
        return integer(real.x), integer(odd.x)

    raw = [[pair(x, y) for y in p] for x in p]
    form = tuple(tuple(v[h] for v in row) for h in (0, 1) for row in raw)
    actions = {k: [[(i, v.x) for i, v in enumerate(model['edges'][j, k]) if v]
                   for j in range(len(p))] for k in LETTERS}
    return form, actions


def targets(form, actions, k):
    data = advance(form, actions[k])
    n = len(actions[k])
    return tuple(zip(*data[:n]))+tuple(tuple(-x for x in row) for row in zip(*data[n:]))


def pack(blocks):
    return [x for block in blocks for row in block for x in row]


def subtract(x, a, y, b):
    return [a*t-b*u for t, u in zip(x, y, strict=True)]


def reduce_vector(x, coeff, basis):
    # Fraction-free elimination with the same transformation on recipes.
    for pivot, (row, weights) in basis.items():
        if not x[pivot]:
            continue
        a, b = row[pivot], x[pivot]
        d = gcd(a, b)
        a, b = a//d, b//d
        x = subtract(x, a, row, b)
        coeff = subtract(coeff, a, weights, b)
        g = gcd(*coeff)
        if g > 1:
            g = gcd(g, *x)
            if g > 1:
                x = [t//g for t in x]
                coeff = [t//g for t in coeff]
    return x, coeff


def synthesize(models, powers=False):
    answers = {}
    stats = dict(proposals=0, retained=0, depth=0, status='closed')
    for letters in (list(LETTERS) if powers else [LETTERS]):
        basis, words = {}, []
        pending = {k: (pack(targets(g, a, k) for g, a in models), [1]+[0]*128)
                   for k in letters}
        queue = [('', [g for g, a in models])]
        for word, blocks in queue:
            if stats['proposals'] >= 600 or len(word) > 12 or stats['retained'] >= 128:
                stats['status'] = 'cap'
                break
            stats['proposals'] += 1
            rep = [0]*129
            rep[1+len(words)] = 1
            v, rep = reduce_vector(pack(blocks), rep, basis)
            pivot = next((i for i, x in enumerate(v) if x), None)
            if pivot is None:
                continue
            basis[pivot] = v, rep
            words.append(word)
            stats['retained'] += 1
            stats['depth'] = max(stats['depth'], len(word))
            for k, (x, coeff) in list(pending.items()):
                x, coeff = reduce_vector(x, coeff, {pivot: (v, rep)})
                if any(x):
                    pending[k] = x, coeff
                else:
                    answers[k] = {w: Q(-t, coeff[0]) for w, t in zip(words, coeff[1:]) if t}
                    del pending[k]
            if not pending:
                break
            # Prepending corresponds to right multiplication in column order.
            for k in letters:
                queue.append((k+word, [advance(block, a[k])
                                       for block, (_, a) in zip(blocks, models)]))
        if not pending:
            continue
        if stats['status'] == 'cap':
            break
        stats['status'] = 'incomplete'
    return answers, stats


class Memory:
    def __init__(self):
        self.examples = {}
        self.rules = {}

    def study(self, name, read, measure):
        meter = {}
        model = base.learn(read, measure, name, meter, orient=False)
        if model['status'] != 'certified':
            return model, {}, {}
        models = self.examples.setdefault(name, [])
        models.append(observe(model, meter[name]))
        self.rules[name], stats = synthesize(models)
        return model, self.rules[name], stats


class Virtual:
    def __init__(self, lamp, rules):
        self.lamp, self.rules = lamp, rules
        self.cost = self.terms = self.pairs = self.inner_calls = 0
        self.seen = {}
        self.used = set()
        self.rewrite = lru_cache(None)(self._rewrite)
        self.inner = lru_cache(None)(self._inner)

    def read(self, word):
        if word not in self.seen:
            if len(word) > 128 or self.cost+2*len(word) > 2000000 or len(self.seen) >= 25000:
                raise Stop('physical cap')
            self.cost += 2*len(word)
            self.seen[word] = self.lamp(word)
        return self.seen[word]

    def _rewrite(self, word):
        if not word:
            return {'': Q(1)}
        k = word[-1]
        if k not in self.rules:
            raise Stop('missing rule')
        self.used.add(k)
        out = {}
        for suffix, u in self.rewrite(word[:-1]).items():
            for p, v in self.rules[k].items():
                self.terms += 1
                if self.terms > 100000:
                    raise Stop('expression cap')
                t = p+suffix
                out[t] = out.get(t, Q(0))+u*v
        return {p: v for p, v in out.items() if v}

    def _inner(self, x, y):
        if x is None or y is None:
            return Z
        self.inner_calls += 1
        return sum((QQ_I(v)*self.read(y+p) for p, v in self.rewrite(x).items()), Z)

    def square(self, x):
        q = self.inner(x, x)
        if q.y or q.x < 0:
            raise Stop('bad length')
        return q

    def measure(self, x, y):
        self.pairs += 1
        z = self.inner(x, y)
        if z != flip(self.inner(y, x)):
            raise Stop('asymmetry')
        return self.square(x)+self.square(y)+QQ_I(2*z.x)

    def run(self):
        # Same code as the real rig. No synthetic phase reference.
        return base.learn(self.read, self.measure, 'virtual', {}, orient=False)

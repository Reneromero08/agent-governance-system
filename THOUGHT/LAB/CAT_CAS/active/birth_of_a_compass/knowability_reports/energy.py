"""Find action combinations and certify a span with a single energy identity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_energy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving primitive actions and a closure test from measured operator identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from itertools import product
from sympy import Matrix, QQ_I
from adjoint import LETTERS, Q, Z, O, advance, pack, reduce_vector, targets
from echo import apply, dot, flip, Stop

IDENTITY = {'': Q(1)}


def energy_target(model):
    g, a = model
    # targets gives (G A)* in two real channels, with the odd sign reversed.
    contributions = [pack([advance(targets(g, a, k), a[k])]) for k in LETTERS]
    return list(map(sum, zip(*contributions)))


def short_sum(models):
    x = [t for model in models for t in energy_target(model)]
    words = [''.join(p) for d in range(3) for p in product(LETTERS, repeat=d)]
    coeff = [1]+[0]*len(words)
    basis = {}
    for i, w in enumerate(words):
        blocks = []
        for g, a in models:
            v = g
            for k in reversed(w):
                v = advance(v, a[k])
            blocks.append(v)
        rep = [0]*len(coeff)
        rep[i+1] = 1
        v, rep = reduce_vector(pack(blocks), rep, basis)
        pivot = next((j for j, t in enumerate(v) if t), None)
        if pivot is None:
            continue
        basis[pivot] = v, rep
        x, coeff = reduce_vector(x, coeff, {pivot: (v, rep)})
        if not any(x):
            return ({w: Q(-c, coeff[0]) for w, c in zip(words, coeff[1:]) if c},
                    dict(proposed=i+1, retained=len(basis)))
    return None, dict(proposed=len(words), retained=len(basis))


def invent(rules):
    # Derive a basis of all degree-one actions whose adjoints are short.
    words = sorted({p for rule in rules.values() for p in rule})
    high = [p for p in words if len(p) > 1]
    constraints = Matrix([[rules[k].get(p, 0) for k in LETTERS] for p in high]
                         or [[0]*len(LETTERS)])
    out = []
    for x in constraints.nullspace():
        p = {k: Q(int(t.p), int(t.q)) for k, t in zip(LETTERS, x) if t}
        q = {w: sum((b*rules[k].get(w, 0) for k, b in p.items()), Q(0)) for w in words}
        q = {w: t for w, t in q.items() if t}
        assert all(len(w) <= 1 for w in q)
        out.append((p, q))
    return out


class Solver:
    def __init__(self, read, rules, total, mode):
        self.lamp, self.total, self.mode = read, total, mode
        self.cheap = [] if mode == 'ordinary' else invent(rules)
        self.raw = [({k: Q(1)}, rules[k]) for k in LETTERS]
        self.cache, self.edges, self.events = {}, {}, []
        self.basis = [(IDENTITY, IDENTITY)]
        self.inv = [[O]]
        self.ops = self.terms = self.defects = self.tests = self.norms = 0

    def ask(self, word):
        if word not in self.cache:
            if len(word) > 128 or len(self.cache) >= 25000 or self.ops+2*len(word) > 2000000:
                raise Stop('physical cap')
            self.cache[word] = self.lamp(word)
            self.ops += 2*len(word)
        return self.cache[word]

    def charge(self, a, b):
        count = len(a)*len(b)
        if self.terms+count > 2000000:
            raise Stop('polynomial cap')
        self.terms += count

    def compose(self, a, b):
        self.charge(a, b)
        out = {}
        for w, x in a.items():
            for t, y in b.items():
                p = w+t
                out[p] = out.get(p, Q(0))+x*y
        return {p: x for p, x in out.items() if x}

    def pair(self, dual, forward):
        self.charge(dual, forward)
        a = b = Q(0)
        for p, x in forward.items():
            for q, y in dual.items():
                z = self.ask(p+q)
                a += x*y*z.x
                b += x*y*z.y
        return QQ_I(a, b)

    def project(self, f):
        col = [self.pair(q, f) for _, q in self.basis]
        coords = apply(self.inv, col)
        squared = dot([flip(t) for t in col], coords)
        if squared.y or squared.x < 0:
            raise Stop('invalid projection')
        return coords, squared

    def try_add(self, j, index, fast, f, coords, squared):
        side = self.cheap if fast else self.raw
        self.norms += 1
        q = self.compose(side[index][1], self.basis[j][1])
        d = self.pair(q, f)-squared
        if d.y or d.x < 0:
            raise Stop('invalid residual')
        if not d:
            return False
        u = [flip(t)/d for t in coords]
        self.inv = [[t+x*y for t, y in zip(row, u)]+[-x/d]
                    for row, x in zip(self.inv, coords)]+[[-y for y in u]+[O/d]]
        self.basis.append((f, q))
        self.events.append(dict(j=j, kind='derived' if fast else 'escape', index=index,
                                residual=str(d), reads=len(self.cache), ops=self.ops))
        return True

    def run(self):
        if self.ask('') != O:
            raise Stop('bad source')
        if self.total is None and self.mode != 'individual':
            raise Stop('no identity')
        next_cheap = 0
        for j, (x, adj) in enumerate(self.basis):
            while True:
                while next_cheap < len(self.basis):
                    i = next_cheap
                    next_cheap += 1
                    for k, (a, _) in enumerate(self.cheap):
                        f = self.compose(self.basis[i][0], a)
                        self.try_add(i, k, True, f, *self.project(f))
                proposed = []
                for a, _ in self.raw:
                    f = self.compose(x, a)
                    proposed.append((f, *self.project(f)))
                if self.mode != 'individual':
                    self.tests += 1
                    missing = self.pair(adj, self.compose(x, self.total))-sum(
                        (item[2] for item in proposed), Z)
                    if missing.y or missing.x < 0:
                        raise Stop('invalid energy')
                    if not missing:
                        break
                    self.defects += 1
                    if self.mode == 'sealed':
                        raise Stop('unresolved')
                if not any(self.try_add(j, k, False, *item) for k, item in enumerate(proposed)):
                    if self.mode != 'individual':
                        raise Stop('inconsistent energy')
                    break
            for k, (_, coords, _) in zip(LETTERS, proposed):
                self.edges[j, k] = coords
        for col in self.edges.values():
            col.extend([Z]*(len(self.basis)-len(col)))
        self.outputs = [self.pair(IDENTITY, f) for f, _ in self.basis]

"""Learn serial factor constraints from certified models and compile a periodic probe.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_loom.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing portable interventions from inferred response factors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from itertools import product
from random import Random

from pulse import Experiment, FULL, LETTERS, ONES, Z, O, apply, dot, unit, vector


def basis(candidates):
    # Keep actual witnesses. Echelon vectors are used only to test independence.
    pivots, kept = {}, []
    for word, row in candidates:
        x = row
        for i, b in pivots.items():
            if x[i]:
                x = tuple(v-x[i]*u for v, u in zip(x, b, strict=True))
        j = next((i for i, v in enumerate(x) if v), None)
        if j is not None:
            pivots[j] = tuple(v/x[j] for v in x)
            kept.append((word, row))
    return kept


def normalize(table):
    items = sorted((w, v) for w, v in table.items() if v)
    return tuple((w, v/items[0][1]) for w, v in items)


def extract(model):
    assert model.status == 'certified'
    n = len(model.P)
    left = [[('', unit(n, 0))]]
    out = model.H[0]
    for size in range(1, n+1):
        level = basis((w+a, apply(model.steps[a], v))
                      for w, v in left[-1] for a in LETTERS)
        left.append(level)
        anchor = next((w for w, v in level if dot(out, v)), None)
        if anchor:
            break
    else:
        return None, [], []
    right = [[('', out)]]
    transposed = {a: tuple(zip(*model.steps[a])) for a in LETTERS}
    for _ in range(size):
        right.append(basis((a+w, apply(transposed[a], v))
                           for w, v in right[-1] for a in LETTERS))
    ranks = []
    for i in range(size+1):
        rows = ((w, tuple(dot(f, v) for _, f in right[size-i]))
                for w, v in left[i])
        ranks.append(len(basis(rows)))
    cuts = [i for i, rank in enumerate(ranks) if rank == 1]
    assert cuts[0] == 0 and cuts[-1] == size
    laws = []
    for l, r in zip(cuts, cuts[1:]):
        if r-l > 5:
            continue
        table = {}
        for letters in product(LETTERS, repeat=r-l):
            w = ''.join(letters)
            table[w] = model.predict(0, anchor[:l]+w+anchor[r:], 0)
        laws.append(normalize(table))
    return anchor, ranks, laws


def evaluate(law, rows):
    value = Z
    for w, v in law:
        for a, row in zip(w, rows, strict=True):
            v *= vector(row)[int(a)]
        value += v
    return value


def extend(cycle, length, offset=0):
    return tuple(cycle[(offset+j) % len(cycle)] for j in range(length))


def compile_cycle(laws):
    if not laws:
        return (ONES,), 0
    memory = max(len(law[0][0]) for law in laws)-1
    history, checks = [], 0
    seen = {}
    for _ in range(4096):
        if len(history) >= memory:
            suffix = tuple(history[len(history)-memory:])
            if suffix in seen:
                cycle = tuple(history[seen[suffix]:])
                for law in laws:
                    for i in range(len(cycle)):
                        checks += 1
                        assert evaluate(law, extend(cycle, len(law[0][0]), i))
                return cycle, checks
            seen[suffix] = len(history)
        for row in FULL:
            for law in laws:
                width = len(law[0][0])
                if width <= len(history)+1:
                    checks += 1
                    if not evaluate(law, history[len(history)+1-width:]+[row]):
                        break
            else:
                history.append(row)
                break
        else:
            break
    return (), checks


class Probe(Experiment):
    def design(self, k):
        if self.cycle and k not in self.used:
            self.used.add(k)
            return extend(self.cycle, k), None
        return tuple(self.rng.choice(FULL) for _ in range(k)), None


class Loom:
    def __init__(self):
        self.memory, self.laws = [], []
        self.cycle, _ = compile_cycle(self.laws)

    def encounter(self, read, target, index, mode):
        assert mode == 'live'
        job = Probe(read, target, tuple(self.memory), mode, Random(917001+index))
        job.cycle, job.used = self.cycle, set()
        job.run()
        for e in job.events:
            self.memory = [e['word']]+[w for w in self.memory if w != e['word']]
        self.latest = None, [], []
        self.checks = 0
        if job.status == 'certified':
            self.latest = extract(job)
            for law in self.latest[2]:
                if law not in self.laws:
                    self.laws.append(law)
            self.cycle, self.checks = compile_cycle(self.laws)
        return job


def attempt(read, proposal):
    # Sensor-only task. Empty/absent schedule means explicit abstention.
    memo, steps = {}, []
    def ask(p):
        if p not in memo:
            memo[p] = read(p)
        return memo[p]
    for k in range(2, 129):
        p = proposal(k)
        if not p:
            return None, None, []
        delta = ask(p)
        if not delta:
            continue
        original = p
        for i, s in enumerate(original):
            if len(s) == 1:
                continue
            for j, a in enumerate(LETTERS):
                q = p[:i]+(a,)+p[i+1:]
                x = ask(q) if j < 3 else delta/vector(s)[j]
                if x:
                    p, delta = q, x
                    steps.append((i, a, str(x)))
                    break
        assert ask(p) == delta and delta
        return ''.join(p), original, steps
    return None, None, []

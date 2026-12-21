"""Induce affine restrictions on partial tables under arbitrary letter renaming.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_chord.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing shared constraints from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from itertools import combinations, permutations, product
from pulse import Z, vector
from relay import FULL, LETTERS, PHASE, choose, sequence, isolate

KEYS = tuple(''.join(p) for p in combinations(LETTERS, 2))
SLOTS = range(len(KEYS))
ALL = tuple(product(range(4), repeat=len(KEYS)))
UNIVERSE = (1 << len(ALL))-1
VALUE = {(i, x): sum(1 << n for n, t in enumerate(ALL) if t[i] == x)
         for i in SLOTS for x in range(4)}
ROOTS = tuple(vector('+'+c+'++')[1] for c in PHASE)
# At the first slot the row is one. Other starts multiply both terms
# by the same nonzero factor. No assumption about how the ratios arise.
SAFE = {(j, z): frozenset(p for p in FULL if
         vector(p)[int(b)]+v*vector(p)[int(a)] != Z)
        for j, (a, b) in enumerate(KEYS) for z, v in enumerate(ROOTS)}


def matches(row):
    mask = UNIVERSE
    for j, value in row.items():
        mask &= VALUE[j, value]
    return mask


def renamed(row):
    for p in permutations(LETTERS):
        result = {}
        for j, value in row.items():
            a, b = (p[int(c)] for c in KEYS[j])
            key = a+b if a < b else b+a
            result[KEYS.index(key)] = value if a < b else -value % 4
        yield result


def hull(data):
    # A translate of a subgroup, including order-two differences.
    base = min(data)
    reached = {base}
    for point in sorted(data):
        if point in reached:
            continue
        step = tuple(x-y for x, y in zip(point, base))
        reached |= {tuple((x+k*d) % 4 for x, d in zip(t, step))
                    for t in reached for k in (1, 2, 3)}
    return reached


def unrestricted_faces(rows, k):
    return all(len({v[:j]+v[j+1:] for v in rows}) == 4**(k-1) for j in range(k))


class Theory:
    def __init__(self):
        self.data = {}
        self.rules = {}
        self.space = UNIVERSE
        self.rebuilds = 0

    def observe(self, row):
        changed, broken = set(), set()
        for variant in renamed(row):
            for k in range(2, len(row)+1):
                for s in combinations(sorted(variant), k):
                    sample = tuple(variant[j] for j in s)
                    seen = self.data.setdefault(s, set())
                    if sample not in seen:
                        changed.add(s)
                        seen.add(sample)
                        if s in self.rules and sample not in self.rules[s][0]:
                            broken.add(s)
        for s in sorted(changed):
            self.rebuilds += 1
            values = hull(self.data[s])
            if len(values) < 4**len(s) and unrestricted_faces(values, len(s)):
                mask = 0
                for t in values:
                    mask |= matches(dict(zip(s, t)))
                self.rules[s] = values, mask
            else:
                self.rules.pop(s, None)
        self.space = UNIVERSE
        for _, mask in self.rules.values():
            self.space &= mask
        return sorted(broken)

    def infer(self, row):
        possible = self.space & matches(row)
        extra = {}
        if possible:
            for i in SLOTS:
                if i not in row:
                    choices = [x for x in range(4) if possible & VALUE[i, x]]
                    if len(choices) == 1:
                        extra[i] = choices[0]
        return possible.bit_count(), extra

    def summary(self):
        return dict(size=self.space.bit_count(), rebuilds=self.rebuilds,
                    rules=[(s, len(x)) for s, (x, _) in sorted(self.rules.items())])


def measure(ask, word):
    original = ask(tuple(word))
    row = {}
    for i, (a, b) in enumerate(zip(word, word[1:])):
        if a == b:
            continue
        swapped = ask(tuple(word[:i]+b+a+word[i+2:]))
        if swapped:
            key, v = (a+b, swapped/original) if a < b else (b+a, original/swapped)
            j = KEYS.index(key)
            z = ROOTS.index(v)
            assert row.setdefault(j, z) == z
    return row


def admissible(row):
    result = frozenset(FULL)
    for item in row.items():
        result &= SAFE[item]
    return result


class Chord:
    def __init__(self, arm):
        self.arm = arm
        self.memory = []
        self.theory = Theory()

    def plans(self, index):
        records, inference = [], []
        for winner, row in self.memory:
            n, extra = self.theory.infer(row) if self.arm == 'live' else (None, {})
            good = admissible(row | extra)
            inference.append(dict(count=n, extra=extra, fallback=not good))
            records.append((winner, good or admissible(row)))
        plan, selected = choose(records, index, self.arm)
        return plan, selected, inference

    def encounter(self, read, index):
        plan, selected, inference = self.plans(index)
        out = dict(plan=plan, selected=selected, inference=inference, winner=None, word=None)
        log = {}
        def ask(w):
            if w not in log:
                log[w] = read(w)
            return log[w]
        for trial, p in enumerate(plan):
            seq = tuple(sequence(p, 64))
            for k in range(2, 65):
                v = ask(seq[:k])
                if not v:
                    continue
                word = isolate(ask, seq[:k], v)
                out.update(winner=p, word=word, position=trial, solve_reads=len(log))
                if self.arm in ('live', 'measured'):
                    row = measure(ask, word)
                    out['row'] = row
                    if self.arm == 'live':
                        predictions = {}
                        for j in row:
                            n, extra = self.theory.infer({a: z for a, z in row.items() if a != j})
                            predictions[j] = (n, extra.get(j))
                        out.update(predictions=predictions, before=self.theory.infer(row),
                                   broken=self.theory.observe(row), after=self.theory.summary())
                    self.memory.append((p, row))
                elif self.arm == 'recent':
                    self.memory.append((p, {}))
                return out
        return out

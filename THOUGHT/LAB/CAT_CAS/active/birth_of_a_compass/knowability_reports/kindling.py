"""Close measured switch predicates under compatible changes of coordinates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kindling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive control from conditional actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter
from switchyard import WORD, insert, interpolate, reduce_row


def flatten(*parts):
    out = []
    for w in parts:
        if w is None:
            return None
        for p in w:
            if out and out[-1] == p:
                out.pop()
            else:
                out.append(p)
    return tuple(out) if len(out) <= WORD else None


def pick(mask, sequence):
    return flatten(*(w for i, w in enumerate(sequence) if mask >> i & 1))


def scale(word):
    return len(word) if word is not None else WORD+1


def recover(obs):
    # Register changes name the unknown directions. Work in these new
    # coordinates only after interpolation has been paid for.
    laws, dirs = [], []
    for rows in obs.tables:
        assert len(rows) == len(obs.tests)
        law = {}
        for x in obs.tests:
            remainder, v = reduce_row(rows, obs.feature(x), 0)
            assert not remainder
            law[x] = v
        v, = set(law.values())-{0}
        dirs.append(v)
        laws.append(law)
    image = [0]
    for v in dirs:
        assert v not in image
        image += [x ^ v for x in image]
    guards = []
    for v, law in zip(dirs, laws, strict=True):
        values = [interpolate(law, x) for x in image]
        assert set(values) == {0, v}
        guards.append(sum(1 << i for i, d in enumerate(values) if d))
    return dirs, image, guards


class Space:
    def __init__(self, primitive, p):
        self.rows = {}
        self.masks, self.words = [], []
        self.add(primitive, lambda: (p,))

    def add(self, mask, make):
        if not insert(self.rows, mask, 1 << len(self.words))[0]:
            return False
        self.masks.append(mask)
        self.words.append(make())
        return True

    def solve(self, goal):
        left, combo = reduce_row(self.rows, goal, 0)
        return None if left else pick(combo, self.words)

    def ordered(self):
        return sorted(zip(self.masks, self.words), key=lambda item: scale(item[1]))


class Closure:
    def __init__(self, guards, mode):
        self.n = len(guards)
        self.goal = (1 << (1 << self.n))-1
        self.low = [self.goal//(1+(1 << (1 << j))) for j in range(self.n)]
        self.mode = mode
        self.spaces = [Space(g, p) for p, g in enumerate(guards)]
        self.snapshots, self.birth, self.outputs = [], {}, {}
        self.last, self.cost = {}, Counter()
        assert all(not self.diff(g, p) for p, g in enumerate(guards))

    def diff(self, g, j):
        width = 1 << j
        low = (g ^ (g >> width)) & self.low[j]
        return low | (low << width)

    def kernel(self, j, i):
        s = self.spaces[j]
        if self.mode == 'recursive':
            options = s.ordered()
        else:
            options = [(s.masks[0], s.words[0])]
            if self.mode == 'feedback' and j in self.birth:
                options.append((self.goal, self.outputs[j]))
        pivots, words, masks = {}, [], []
        for h, w in options:
            delta = self.diff(h, i)
            self.cost['derivatives'] += 1
            row, use = insert(pivots, delta, 1 << len(masks))
            masks.append(h)
            words.append(w)
            if not row:
                mask = 0
                for k, value in enumerate(masks):
                    if use >> k & 1:
                        mask ^= value
                assert not self.diff(mask, i)
                if mask:
                    yield mask, pick(use, words)

    def snapshot(self):
        self.snapshots.append([tuple(s.masks) for s in self.spaces])
        for p, s in enumerate(self.spaces):
            if p not in self.birth and not reduce_row(s.rows, self.goal, 0)[0]:
                self.birth[p] = len(self.snapshots)-1
                self.outputs[p] = s.solve(self.goal)

    def round(self):
        # Derive from frozen inputs. No discovery in this wave is visible
        # to another direction until all directions have been processed.
        todo = [[] for _ in self.spaces]
        for i, s in enumerate(self.spaces):
            if len(s.masks) == 1 << (self.n-1):
                continue
            for j, q in enumerate(self.spaces):
                if i == j:
                    continue
                size = len(q.masks) if self.mode == 'recursive' else int(
                    self.mode == 'feedback' and j in self.birth)
                key = (len(s.masks), size)
                if self.last.get((i, j)) == key:
                    continue
                self.last[i, j] = key
                ops = list(self.kernel(j, i))
                if not ops:
                    continue
                piv = {}
                for g, w in s.ordered():
                    d = self.diff(g, j)
                    self.cost['derivatives'] += 1
                    if not insert(piv, d, 0)[0]:
                        continue
                    for h, v in ops:
                        self.cost['products'] += 1
                        result = d & h
                        if result and reduce_row(s.rows, result, 0)[0]:
                            todo[i].append((scale(w)+scale(v), result, w, v))
        changed = False
        for s, tasks in zip(self.spaces, todo):
            tasks.sort(key=lambda t: t[0])
            for _, result, w, v in tasks:
                if s.add(result, lambda: flatten(w, v, w, v)):
                    changed = True
                if len(s.masks) == 1 << (self.n-1):
                    break
        return changed

    def run(self):
        self.snapshot()
        while len(self.birth) < self.n:
            if not self.round():
                break
            self.snapshot()
        self.cost['stored_symbols'] = sum(len(w) for s in self.spaces for w in s.words if w)
        self.cost['ranks'] = sum(len(s.words) for s in self.spaces)
        self.cost['long_intermediates'] = sum(w is None for s in self.spaces for w in s.words)
        return self

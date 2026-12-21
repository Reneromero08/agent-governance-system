"""A pulse program certified against all remaining quadratic guards.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_contrast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, universal control from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from itertools import combinations
from random import Random

from switchyard import Direct, Cap, LIMIT, WORD, grid, insert, join, move, reduce_row


class Law:
    def __init__(self, n, features):
        self.n = n
        self.feat = features
        self.rows = {}
        self.v = 0
        self.maybe_constant = True
        self.known = {}

    def add(self, x, d):
        if not d:
            self.maybe_constant = False
        if x in self.known:
            assert self.known[x] == d
            return
        new = d and not self.v
        if d:
            assert not self.v or self.v == d
            self.v = d
        self.known[x] = d
        self.put(x, d)
        if new:
            # Translation invariance of a quadratic is an affine
            # identity, including on as yet unmeasured backgrounds.
            for x in [0]+[1 << i for i in range(self.n)]:
                insert(self.rows, self.feat(x) ^ self.feat(x ^ d), 0)

    def put(self, x, d):
        pivot, b = insert(self.rows, self.feat(x), int(bool(d)))
        assert pivot or not b

    def unknown(self, x):
        return bool(reduce_row(self.rows, self.feat(x), 0)[0])

    def symbol(self, x):
        # The low bit is the observed part. Every other surviving bit
        # is a free coefficient shared by all arguments of this law.
        row, b = self.feat(x), 0
        for j in sorted(self.rows, reverse=True):
            if row >> j & 1:
                a, c = self.rows[j]
                row, b = row ^ a, b ^ c
        return (row << 1) | b


def columns(n, law, directions):
    # Represent translated quadratic functions by their coefficients
    # in x. Column labels are masks of controller subsets to invoke.
    width = 2+n+n*(n-1)//2
    units = [1 << i for i in range(n)]
    bits = [1 << i for i in range(len(directions))]
    cache = {}
    def at(x):
        if x not in cache:
            cache[x] = law.symbol(x)
        return cache[x]
    def pack(seq):
        return sum(value << (width*i) for i, value in enumerate(seq))
    def square(a, b):
        return at(0) ^ at(a) ^ at(b) ^ at(a ^ b)
    if law.maybe_constant:
        raw = [at(0)] + [at(0) ^ at(u) for u in units]
        raw.extend(square(a, b) for a, b in combinations(units, 2))
        yield pack(raw), (0,)
    for i, a in enumerate(directions):
        yield pack([at(0) ^ at(a)]+[square(a, u) for u in units]), (0, bits[i])
    for i, j in combinations(range(len(directions)), 2):
        yield square(directions[i], directions[j]), (0, bits[i], bits[j], bits[i] | bits[j])


def solution(n, law, directions):
    if not law.v:
        return None
    span = {}
    for col, masks in columns(n, law, directions):
        insert(span, col, sum(1 << i for i in masks))
        left, use = reduce_row(span, 1, 0)
        if not left:
            return tuple(i for i in range(use.bit_length()) if use >> i & 1)
    return None


def assemble(p, shifts, words):
    # Move between equivalent shift settings without resetting every time.
    remaining, here, parts = set(shifts), 0, []
    while remaining:
        there = min(remaining, key=lambda z: (len(move(here ^ z, words)), z))
        parts.extend((move(here ^ there, words), (p,)))
        here = there
        remaining.remove(here)
    parts.append(move(here, words))
    return join(*parts)


class Compass:
    def __init__(self, n):
        self.n = n
        self.features = Direct(n)
        self.laws = [Law(n, self.features.feature) for _ in range(n)]
        self.words, self.ids, self.dirs = [], [], []
        self.events, self.log, self.long = [], [], []
        self.x = self.paid = self.walks = 0
        self.solve_calls = 0

    def available(self):
        return [p for p in range(self.n) if p not in self.ids]

    def execute(self, word):
        if self.paid + len(word) > LIMIT:
            raise Cap()
        for p in word:
            self.x = self.step(p)
            self.paid += 1
        return self.x

    def observe(self, p, parents=(), restore=True):
        x = self.x
        d = self.execute((p,)) ^ x
        self.laws[p].add(x, d)
        self.events.append((self.paid, p, x, d, parents))
        if restore:
            end = self.execute((p,))
            assert x == end

    def survey(self, shifts, pending):
        for mask in shifts:
            word = move(mask, self.words)
            target = self.x
            parents = []
            for i, v in enumerate(self.dirs):
                if mask >> i & 1:
                    target ^= v
                    parents.append(self.ids[i])
            need = [p for p in pending if self.laws[p].unknown(target)]
            if not need:
                continue
            if self.paid + 2*(len(word)+len(need)) > LIMIT:
                raise Cap()
            old = self.x
            far = self.execute(word)
            assert far == target
            for p in need:
                self.observe(p, tuple(parents))
            back = self.execute(word[::-1])
            assert old == back

    def try_one(self, probe=True):
        order = sorted(range(len(self.ids)), key=lambda i: (len(self.words[i]), i))
        for p in self.available():
            law = self.laws[p]
            self.solve_calls += 1
            masks = solution(self.n, law, [self.dirs[i] for i in order])
            if masks is None:
                continue
            shifts = tuple(sum(1 << j for i, j in enumerate(order) if m >> i & 1) for m in masks)
            word = assemble(p, shifts, self.words)
            if len(word) > WORD:
                self.long.append((len(self.ids), p, len(word)))
                continue
            if probe:
                old = self.x
                if self.paid + 2*len(word) > LIMIT:
                    raise Cap()
                far = self.execute(word)
                back = self.execute(word[::-1])
                assert far == old ^ law.v and back == old
            self.ids.append(p)
            self.dirs.append(law.v)
            self.words.append(word)
            self.log.append(dict(p=p, delta=law.v, word=word, shifts=shifts, rank=len(law.rows),
                                 cut=len(self.events), paid=self.paid, walk=self.walks))
            return True
        return False

    def offline(self):
        while self.try_one(False):
            pass
        return self.log

    def run(self, step, seed):
        self.step = step
        rng = Random(seed)
        try:
            while len(self.ids) < self.n:
                basis = {}
                while True:
                    pending = self.available()
                    root = [p for p in pending if self.laws[p].maybe_constant]
                    old_rank = len(basis)
                    if self.ids:
                        insert(basis, (1 << self.n) | self.x, 0)
                    changed = len(basis) > old_rank
                    if changed:
                        shifts = grid(len(self.ids)) if not old_rank else [0]+[1 << i for i in range(len(self.ids))]
                        self.survey(shifts, pending)
                    else:
                        self.survey([0], root)
                    ready = any(self.laws[p].maybe_constant and self.laws[p].v and
                                len(self.laws[p].rows) == len(self.features.tests) for p in pending)
                    if ready or (changed and (not old_rank or len(basis) == self.n+1)):
                        if self.try_one():
                            break
                    if not any(self.laws[p].maybe_constant for p in pending):
                        if not self.ids or len(basis) == self.n+1:
                            return 'closed'
                    self.observe(rng.randrange(self.n), restore=False)
                    self.walks += 1
            return 'full'
        except Cap:
            return 'budget'

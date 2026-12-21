"""Build open-loop controller words using the board as a measuring instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_switchyard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive synthesis of controls and calibration experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from itertools import combinations

LIMIT = 100_000
WORD = 4_096


class Cap(Exception):
    pass


def grid(n):
    return [0] + [1 << i for i in range(n)] + [
        (1 << i) | (1 << j) for i, j in combinations(range(n), 2)]


def join(*words):
    out = []
    for word in words:
        for pulse in word:
            if out and out[-1] == pulse:
                out.pop()
            else:
                out.append(pulse)
    return tuple(out)


def reduce_row(basis, x, y):
    while x:
        j = x.bit_length()-1
        if j not in basis:
            break
        a, b = basis[j]
        x, y = x ^ a, y ^ b
    return x, y


def insert(basis, x, y):
    x, y = reduce_row(basis, x, y)
    if x:
        basis[x.bit_length()-1] = (x, y)
    return x, y


def move(mask, words):
    return join(*(w for i, w in enumerate(words) if (mask >> i) & 1))


def display(mask, directions):
    z = 0
    for i, d in enumerate(directions):
        if (mask >> i) & 1:
            z ^= d
    return z


def interpolate(values, x):
    # Sum the constant, single and pair finite differences.
    bits = [1 << i for i in range(x.bit_length()) if (x >> i) & 1]
    a = z = values[0]
    for b in bits:
        z ^= a ^ values[b]
    for b, c in combinations(bits, 2):
        z ^= a ^ values[b] ^ values[c] ^ values[b | c]
    return z


def compile_shift(pulse, values, prep):
    # A shifted primitive acts on the same line. Find a combination
    # whose effect is constant at every interpolation point.
    cols = {}
    goal = (1 << len(values))-1
    shifts = sorted(prep, key=lambda t: (len(prep[t]), t))
    pieces = []
    for t in shifts:
        col = sum(interpolate(values, x ^ t) << i for i, x in enumerate(values))
        insert(cols, col, 1 << len(pieces))
        pieces.append(join(prep[t], (pulse,), prep[t][::-1]))
        left, recipe = reduce_row(cols, goal, 0)
        if not left:
            return move(recipe, pieces), tuple(s for i, s in enumerate(shifts) if recipe >> i & 1)
    raise AssertionError('nonzero quadratic firing table has no constant in its shift span')


class Compass:
    def __init__(self, n, read):
        self.n, self.read = n, read
        self.words, self.directions, self.installed = [], [], []
        self.span, self.log, self.reject = {}, [], []
        self.cache = {}
        self.peak_cache = self.experiments = 0

    def run(self, word):
        self.experiments += 1
        trace = self.read(word)
        x = 0
        for p, y in zip(word, trace, strict=True):
            forward = self.cache.setdefault((x, p), y)
            reverse = self.cache.setdefault((y, p), x)
            assert forward == y and reverse == x
            x = y
        self.peak_cache = max(self.peak_cache, len(self.cache))
        return x

    def effect(self, prefix, x, pulse):
        if (x, pulse) not in self.cache:
            measured = self.run(prefix+(pulse,))
            assert measured == self.cache[x, pulse]
        return self.cache[x, pulse] ^ x

    def compatible(self, prefix, y, v, points):
        # Physically reach an affine basis on the far side. If an
        # older control breaks, the proposed chart is not licensed.
        for i, word in enumerate([()] + self.words):
            t = 0 if not i else 1 << (i-1)
            path = prefix + word
            z = y ^ points[t]
            if self.run(path) != z:
                return 'old control changed'
            rest, bits = reduce_row(self.span, z ^ v, 0)
            assert not rest
            left = move(bits, self.words)
            for q in self.installed:
                if self.effect(path, z, q) != self.effect(left, z ^ v, q):
                    return 'old pulse changed'
        return None

    def expand(self):
        coords = grid(len(self.words))
        points = {i: display(i, self.directions) for i in coords}
        prep = {i: move(i, self.words) for i in coords}
        for p in range(self.n):
            if p in self.installed:
                continue
            effects = {i: self.effect(prep[i], x, p) for i, x in points.items()}
            w = next((i for i, v in effects.items() if v), None)
            if w is None:
                self.reject.append((len(self.words), p, 'silent'))
                continue
            v = effects[w]
            assert set(effects.values()) <= {0, v}
            if not reduce_row(self.span, v, 0)[0]:
                self.reject.append((len(self.words), p, 'dependent'))
                continue
            bad = self.compatible(prep[w]+(p,), points[w]^v, v, points)
            if bad:
                self.reject.append((len(self.words), p, bad))
                continue
            guard = {i: int(bool(z)) for i, z in effects.items()}
            word, shifts = compile_shift(p, guard, prep)
            if len(word) > WORD:
                self.reject.append((len(self.words), p, 'long'))
                continue
            if self.run(word) != v:
                self.reject.append((len(self.words), p, 'bad probe'))
                continue
            insert(self.span, v, 1 << len(self.words))
            self.installed.append(p)
            self.directions.append(v)
            self.words.append(word)
            self.log.append(dict(pulse=p, delta=v, word=word, shifts=shifts,
                                 firing=w, table=list(guard.values()),
                                 experiments=self.experiments))
            return True
        return False

    def learn(self):
        try:
            while len(self.words) < self.n:
                if not self.expand():
                    return 'stalled'
            return 'full'
        except Cap:
            return 'budget'

    def request(self, mask):
        left, bits = reduce_row(self.span, mask, 0)
        return None if left else move(bits, self.words)


class Direct:
    """Interpolate all visible displacements from one passive trajectory."""
    def __init__(self, n):
        self.n, self.tests = n, grid(n)
        self.tables = [{} for _ in range(n)]
        self.features = {}
        self.seen = set()

    def feature(self, x):
        if x not in self.features:
            self.features[x] = sum(1 << i for i, m in enumerate(self.tests) if x & m == m)
        return self.features[x]

    def accept(self, x, p, y):
        if x != y:
            self.seen.add(p)
        insert(self.tables[p], self.feature(x), x ^ y)
        return all(len(t) == len(self.tests) for t in self.tables)

    def simulate(self, word):
        x = 0
        out = []
        for p in word:
            left, v = reduce_row(self.tables[p], self.feature(x), 0)
            assert not left
            x ^= v
            out.append(x)
        return out

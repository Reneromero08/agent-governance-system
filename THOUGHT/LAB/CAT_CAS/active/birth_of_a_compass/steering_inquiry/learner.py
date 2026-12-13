"""Choose a query from anonymous columns, paid comparisons and the two possible tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from dataclasses import dataclass

ROWS = range(96)
SITES = range(16)
ALL = (1 << 96)-1
FULL = 1023
TABLE = (1 << 1024)-1
ARMS = ("scrambled", "stable", "fair")
METHODS = ("forecast", "equal", "split", "reverse")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def indices(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length()-1
        bits ^= low


def subwords(word):
    value, current = 0, word
    while True:
        value |= 1 << current
        if current == 0:
            return value
        current = (current-1) & word


LOWER = tuple(subwords(w) for w in range(1024))
UPPER = tuple(sum(1 << (FULL ^ i) for i in indices(LOWER[FULL ^ w])) for w in range(1024))


class Tables:
    """Two monotone completions bracket every table compatible with the observations."""

    def __init__(self):
        self.words = [0]*96
        self.yes = self.no = 0

    def update(self, failures, pool):
        for h in ROWS:
            w = ((self.words[h] << 1) & FULL) | (failures >> h & 1)
            self.words[h] = w
            if pool is not None:
                if pool >> h & 1:
                    self.yes |= LOWER[w]
                else:
                    self.no |= UPPER[w]
        check(not self.yes & self.no, "Contradictory membership feedback")
        return TABLE ^ (self.yes | self.no)


def row_patterns(cols):
    return tuple(sum(((c >> h) & 1) << j for j, c in enumerate(cols)) for h in ROWS)


@dataclass(frozen=True)
class Model:
    # Unnormalized masses with a common power of 64 suppressed.
    slope: int
    direct: int
    unit: int
    coin: int
    latent: tuple

    @classmethod
    def start(cls, warmup, slope):
        check(len(warmup) == 12 and slope in range(5), "Invalid training input")
        surviving = ALL
        for failures in warmup:
            surviving &= ~failures
        n = surviving.bit_count()
        check(n, "No viable reference")
        return cls(slope, ALL, n, 96*n, tuple((a, (1,)*96) for a in indices(surviving)))

    def mass(self):
        return self.direct.bit_count()*self.unit+self.coin+sum(sum(v) for _, v in self.latent)

    def agreement(self, patterns, a, b):
        return 32+self.slope*(8-(patterns[a] ^ patterns[b]).bit_count())

    def forecast(self, cols, patterns):
        positive = [(self.direct & col).bit_count()*self.unit*64+self.coin*32 for col in cols]
        for a, values in self.latent:
            match = sum(v*self.agreement(patterns, a, b) for b, v in enumerate(values))
            miss = 64*sum(values)-match
            for j, c in enumerate(cols):
                positive[j] += match if c >> a & 1 else miss
        return positive, self.mass()*64

    def observe(self, patterns, failures):
        latent = []
        for a, values in self.latent:
            agree = [self.agreement(patterns, a, b) for b in ROWS]
            hit = not failures >> a & 1
            latent.append((a, tuple(v*(p if hit else 64-p) for v, p in zip(values, agree, strict=True))))
        return Model(self.slope, self.direct & ~failures, self.unit*64, self.coin*32, tuple(latent))


def target_sets(past, gap, steps):
    """Row masks still compatible with hitting the gap in exactly 1..steps ticks."""
    layers = []
    for t in range(1, steps+1):
        possible = ALL
        for age, observed in enumerate(reversed(past[-(10-t):]), start=t):
            possible &= observed if gap >> age & 1 else ALL ^ observed
        layers.append((possible, gap >> (t-1) & 1))
    return layers


def choice(method, cols, pool, layers, probabilities):
    one, scale = probabilities
    if method == "split":
        scores = [(-abs(pool.bit_count()-2*(pool & c).bit_count()),) for c in cols]
    else:
        check(method in ("equal", "forecast", "reverse"), "Unknown query policy")
        scores = []
        for j, col in enumerate(cols):
            p = one[j] if method != "reverse" else scale-one[j]
            if method == "equal":
                p = scale//2
            score = []
            for eligible, need in layers:
                # A row with this sign would realize the required conflict bit
                # if the local outcome were one.
                if_one = col ^ (need*ALL)
                score.append(p*bool(eligible & if_one)+(scale-p)*bool(eligible & ~if_one))
            scores.append(tuple(score))
    top = max(scores)
    return scores.index(top), scores.count(top)

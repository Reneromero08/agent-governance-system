"""Carry competing delay bands, open them on coarse evidence and challenge proposals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B expand.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from functools import lru_cache
from typing import NamedTuple

LOOKS = (512, 1024, 1536)
POLICIES = ("adaptive", "fallback", "narrow", "wide")
BANDS = (0, 1, 2)
BAND_SIZE = 128
GATE, SCREEN, VERIFY = 137600, 409600, 400
POW3 = tuple(3**i for i in range(LOOKS[-1]+1))
PARITY = tuple(bytes((k & x).bit_count() % 2 for x in range(8)) for k in range(8))


def groups(band):
    """Offsets are the oldest of three past signs. Last group overlaps by one."""
    base = band*BAND_SIZE
    return tuple(range(base+3, base+127, 3)) + (base+128,)


def word_count(n):
    return (n+63)//64


def price(trace):
    return sum(1+x.bit_count() for x, _ in trace)


def packed(trace):
    """Bit t stores reading t. Each subset supplies a parity correction."""
    columns = [0, 0, 0]
    y = 0
    for t, (x, sign) in enumerate(trace):
        if not (0 <= x < 8 and sign in (0, 1)):
            raise ValueError("Not a switch/sign pair")
        y |= sign << t
        for i in range(3):
            columns[i] |= ((x >> i) & 1) << t
    words = [y]
    for column in columns:
        words.extend([z ^ column for z in words])
    return tuple(words)


def first_hit(n, predicate):
    low, high = -1, n+1
    while high-low > 1:
        mid = (low+high)//2
        if predicate(mid):
            high = mid
        else:
            low = mid
    return high


@lru_cache(maxsize=None)
def group_limit(m):
    return first_hit(m, lambda r: 5**r * POW3[m-r] >= GATE << (2*m))


def median_word(z):
    return (z & (z >> 1)) | ((z | (z >> 1)) & (z >> 2))


def matches(z, reference, n, j):
    return n-j-(((z >> j) ^ reference) & ((1 << (n-j))-1)).bit_count()


class View:
    """Pure prefix computations. Cache only for sharing identical policy purchases."""

    def __init__(self, prefix):
        self.n = len(prefix)
        self.cost = price(prefix)
        self.words = packed(prefix)
        self._majority = None
        self._exact, self._gates = {}, {}

    def group_passes(self, band):
        if band not in self._gates:
            if self._majority is None:
                self._majority = tuple(map(median_word, self.words))
            self._gates[band] = sum(
                matches(z, v, self.n, end) >= group_limit(self.n-end)
                for z, v in zip(self.words, self._majority, strict=True) for end in groups(band))
        return self._gates[band]

    def proposals(self, band):
        if band not in self._exact:
            base = band * BAND_SIZE
            eligible = []
            for h, z in enumerate(self.words):
                for j in range(base+1, base+BAND_SIZE+1):
                    count = matches(z, z, self.n, j)
                    if POW3[count] >= SCREEN << (self.n-j):
                        eligible.append((POW3[count] << j, h, j))
            self._exact[band] = tuple(eligible)
        return self._exact[band]


def winner(candidates, refused):
    ranked = sorted((s, h, j) for s, h, j in candidates if (h, j) not in refused)
    if not ranked or (len(ranked) > 1 and ranked[-1][0] == ranked[-2][0]):
        return None
    return ranked[-1][1:]


def blocks(j):
    return (768+j-1)//j


@lru_cache(maxsize=4096)
def starts(j, u):
    """Lower endpoints for disjoint consecutive u-lane visits inside each block."""
    if not 1 <= u <= j <= 384:
        raise ValueError("Bad lag")
    width = 2*j
    single = sum(((1 << min(u, width-u-i))-1) << i for i in range(0, width-u, 2*u))
    return single * (((1 << (blocks(j)*width))-1)//((1 << width)-1))


@lru_cache(maxsize=None)
def shorter_limit(m):
    # Smallest r for which the shorter lag survives.
    return first_hit(m, lambda r: VERIFY * 7**r * 3**(m-r) > 5**m)


class Challenge(NamedTuple):
    accepted: bool
    cost: int
    readings: int
    comparisons: int
    hits: int
    pairs: int
    competitors: int


def verify_candidate(proposal, trace):
    h, j = proposal
    size = len(trace)
    if size != 2*j*blocks(j):
        raise ValueError("Incomplete challenge")
    z = sum((sign ^ PARITY[h][x]) << t for t, (x, sign) in enumerate(trace))
    m = size//2
    hits = m - (((z >> j) ^ z) & starts(j, j)).bit_count()
    enough = 7**hits * 3**(m-hits) >= VERIFY * 5**m
    unresolved = 0
    for u in range(1, j):
        mask = starts(j, u)
        count = mask.bit_count()
        r = count - (((z >> u) ^ z) & mask).bit_count()
        unresolved += r >= shorter_limit(count)
    return Challenge(enough and not unresolved, price(trace), size, j*word_count(size),
                     hits, m, unresolved)


def decide(policy, buy, challenge):
    """Only prefix statistics and the acceptance bit influence subsequent purchases."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    opened = set(BANDS) if policy == "wide" else {0}
    refused = []
    decisions = []
    exact = grouped = 0
    accepted = None
    for n in LOOKS:
        view = buy(n)
        if view.n != n:
            raise ValueError("Wrong prefix")
        candidates = [entry for b in sorted(opened) for entry in view.proposals(b)]
        added, passed = [], {}
        proposal = winner(candidates, refused)
        if proposal is None and len(opened) < 3:
            closed = sorted(set(BANDS) - opened)
            if policy == "adaptive":
                passed = {b: view.group_passes(b) for b in closed}
                grouped += 8*word_count(n)*(4 + sum(len(groups(b)) for b in closed))
                added = [b for b in closed if passed[b]]
            elif policy == "fallback":
                added = closed
            if added:
                opened.update(added)
                candidates.extend(entry for b in added for entry in view.proposals(b))
                proposal = winner(candidates, refused)
        exact += 8*BAND_SIZE*word_count(n)*len(opened)
        audit = None
        if proposal is not None:
            audit = challenge(len(refused), proposal)
            if audit.accepted:
                accepted = proposal
            else:
                refused.append(proposal)
        decisions.append(dict(n=n, added=added, groups=passed, proposal=proposal, audit=audit))
        if accepted is not None or len(refused) == 2:
            break
    checks = [step["audit"] for step in decisions if step["audit"]]
    return dict(choice=accepted, bands=sorted(opened), steps=decisions,
                discovery=view.n, read_cost=view.cost+sum(v.cost for v in checks),
                audit_reads=sum(v.readings for v in checks), exact=exact, grouped=grouped,
                audit_words=sum(v.comparisons for v in checks), refusals=len(refused))

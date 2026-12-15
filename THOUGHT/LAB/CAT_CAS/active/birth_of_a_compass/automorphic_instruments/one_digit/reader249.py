"""Schedule one-bit challenges using only the paid clean reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm249.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import defaultdict
from itertools import combinations, permutations
from random import Random

ACTIVE = (1, 2, 4)
ALL = 2047
GATES = ([("on", j) for j in range(11)]
         + [("xor", *p) for p in combinations(range(11), 2)]
         + [("ordered", *p) for p in permutations(range(11), 2)])


def require(ok, why):
    if not ok:
        raise ValueError(why)


def learn(trace, initial, addresses):
    """Use only bare active requests on initially unresolved rows."""
    require(len(addresses) == 3 and sorted(set(addresses)) == list(addresses)
            and all(type(i) is int and 0 <= i < 14 for i in addresses), "Addresses")
    paid = {(i, 0): int(b) for i, b in enumerate(initial)}
    for i, m, bit in trace:
        require((i, m) not in paid and 0 <= i < len(initial) and 0 < m < 16384
                and type(bit) is int and bit in (0, 1), "Invalid transcript")
        paid[i, m] = bit
    masks = [sum(1 << j for k, j in enumerate(addresses) if u >> k & 1) for u in range(8)]
    rows = {}
    for i, b in enumerate(initial):
        if not b:
            require(all((i, m) in paid for m in masks), "Incomplete reference")
            rows[i] = tuple(paid[i, m] for m in masks)
    return rows


def boundaries(rows):
    """Find the order empirically. Require every adjacent transition."""
    order = sorted(range(8), key=lambda u: sum(f[u] for f in rows.values()))
    by_cut = defaultdict(list)
    for i, f in rows.items():
        word = [f[u] for u in order]
        require(word[0] == 0 and word[-1] == 1 and sorted(word) == word, "Not a cut")
        by_cut[word.index(1)].append(i)
    require(set(by_cut) == set(range(1, 8)), "Missing cut")
    probes = []
    for a in ACTIVE:
        k = order.index(a)
        for direction in (1, -1):
            t = k + int(direction > 0)
            options = order[k+1:] if direction > 0 else order[:k]
            probes.append((a, t, by_cut[t], options))
    probes.sort(key=lambda p: (-len(p[3]), -len(p[2]), p[0]))
    require(len(probes[-1][2]) == 2 and probes[-1][3] == [0], "Last block needs two copies")
    return order, dict(by_cut), probes


def diversify(count):
    """Distinct designs via the affine construction from Flash's design job."""
    base = ((0, 1, 2, 3, 4, 7, 9, 10), (0, 1, 4, 5, 6, 8, 9), (0, 2, 3, 5, 7, 8),
            (1, 2, 5, 6, 10), (4, 6, 7, 8), (3, 9, 10))
    require(0 <= count <= 110, "Too many affine images")
    return [[sum(1 << (((j//11+1)*x + j%11) % 11) for x in h) for h in base]
            for j in range(count)]


def ring():
    p = list(range(1, ALL+1))
    Random(249).shuffle(p)
    return p


def arrange(window):
    # Two earlier observations, one on each copy, can precede the last loss.
    # The primary copy also has an earlier subset for the penultimate loss.
    require(len(set(window)) == len(window) and all(0 < x <= ALL for x in window),
            "Invalid audit window")
    small = sorted(window, key=int.bit_count)
    first = small[0]
    high = [x for x in small if x != first and x & first == first]
    for last in reversed(high):
        for second in small:
            if second in (first, last) or second & last != second:
                continue
            pen = next((x for x in reversed(high) if x not in (second, last)), None)
            if pen is not None:
                return [x for x in window if x not in (pen, last)] + [pen, last], second
    raise ValueError("No comparable tail")


def signatures(window):
    """Return nontrivial words for the 176 old gates, reserving weight one."""
    cols = [sum(1 << j for j, h in enumerate(window) if h >> k & 1) for k in range(11)]
    words = (cols + [x ^ y for x, y in combinations(cols, 2)]
             + [x & ~y for x, y in permutations(cols, 2)])
    require(len(set(words)) == len(GATES) and min(w.bit_count() for w in words) >= 2,
            "Old gates would alias")
    return dict(zip(words, GATES))


class Revision(ValueError):
    """Paid replies contradict a requirement of the proposed law."""


class Reader:
    """Responses in a block are packed bits in request order. Each bit costs one."""
    def __init__(self, rows, window, opaque=False):
        self.rows = rows
        self.order, self.cuts, self.blocks = boundaries(rows)
        self.patterns, self.second = arrange(window)
        self.n = len(window)
        require(self.n >= 2 * len(rows) + 8, "Insufficient room for repairs")
        self.opaque = opaque
        if opaque:
            require(self.n == ALL, "A partial scan cannot reconstruct an arbitrary table")
        else:
            self.old = signatures(self.patterns)
            self.prefix = signatures(self.patterns[:-4])
        self.index = {h: j for j, h in enumerate(self.patterns)}
        self.duplicate = self.index[self.second]
        self.masks = (1 << self.n) - 1
        self.cost = [0]
        for h in self.patterns:
            self.cost.append(self.cost[-1] + 1 + h.bit_count())

    def sender(self, block, j):
        ids = self.blocks[block][2]
        return ids[int(block == 5 and j == self.duplicate)]

    def scan(self, batch):
        # Callback receives only (block, start, stop). Read the whole selected
        # batch before using its replies, even when the first bit changes.
        for b, (a, cut, ids, options) in enumerate(self.blocks):
            clean = self.rows[ids[0]][a]
            k = self.n if self.opaque or b < 5 else self.n - 4
            word = batch(b, 0, k) ^ (self.masks >> (self.n-k) if clean else 0)
            if b == 5 and not word:
                while k < self.n and not word:
                    word = (batch(b, k, k+1) ^ clean) << k
                    k += 1
            if word:
                j = (word & -word).bit_length()-1
                if self.opaque:
                    return b, k, ("table", word), j
                if word & (word-1):
                    gate = (self.old if b < 5 else self.prefix).get(word)
                    if gate is None:
                        raise Revision("Outside dictionary")
                else:
                    gate = ("exact", self.patterns[j])
                return b, k, gate, j
        return 5, self.n, None, None

    def audit(self, batch, single):
        b, k, gate, j = self.scan(batch)
        cost = b*self.n + k
        presses = b*self.cost[-1] + self.cost[k]
        if gate is None:
            return dict(law=None, calls=cost, presses=presses, direct={}, first=cost,
                        identified=cost)
        a, cut, ids, options = self.blocks[b]
        h = self.patterns[j]
        extra = {}

        def get(i, u, m):
            nonlocal cost, presses
            key = (i, u, m)
            if key in extra:
                return extra[key]
            # Historical observations are never borrowed as new evidence.
            idx = self.index.get(m)
            if idx is not None:
                for z in range(b+1):
                    if (self.blocks[z][0] == u and self.sender(z, idx) == i
                            and (z < b or idx < k)):
                        # The grader serves a cached raw bit and checks it
                        # belonged to an already returned batch.
                        return single(i, u, m, True)
            extra[key] = single(i, u, m, False)
            cost += 1
            presses += u.bit_count() + m.bit_count()
            return extra[key]

        lo, hi = self.order.index(options[0]), self.order.index(options[-1])
        while lo < hi:
            mid = (lo + hi + 1)//2
            if get(self.cuts[mid][0], a, h):
                lo = mid
            else:
                hi = mid - 1
        q = self.order[lo]
        identified = cost
        first = None
        direct = {}
        # For a gain, look for an activating set with a non-activating
        # strict superset. A monotone gate leaves only the active axes.
        off = None
        if self.opaque and not self.rows[ids[0]][a]:
            word = gate[1]
            def exit_edge():
                while_bits = word
                while while_bits:
                    i = (while_bits & -while_bits).bit_length()-1
                    x = self.patterns[i]
                    for bit in range(11):
                        y = x | (1 << bit)
                        if not (word >> self.index[y]) & 1:
                            return x, y
                    while_bits &= while_bits - 1
                return h, None
            h, off = exit_edge()
        elif gate[0] in ("ordered", "xor") or (gate[0] == "exact" and h < ALL):
            off = ALL
        for i, f in self.rows.items():
            if f[a] == f[q]:
                continue
            if f[a]:
                lower = 0
                if b == 5 and gate[0] == "exact" and j >= self.n-2:
                    # Choose a strict subset already seen on this same copy.
                    lower = next((x for l, x in enumerate(self.patterns[:k])
                                  if self.sender(b, l) == i and x != h and x & h == x), 0)
                x, y = (a, lower), (a, h)
            elif off is not None:
                x, y = (a, h), (a, off)
            else:
                other = next((a | v for v in ACTIVE if v != a and not f[a | v]), None)
                if other is None:
                    continue
                x, y = (a, h), (other, h)
            if get(i, *x) != 1 or get(i, *y) != 0:
                raise Revision("Contradiction failed")
            direct[i] = (x, y)
            if first is None:
                first = cost
        return dict(law=(a, q, gate), calls=cost, presses=presses, direct=direct,
                    first=first if first is not None else cost, identified=identified)

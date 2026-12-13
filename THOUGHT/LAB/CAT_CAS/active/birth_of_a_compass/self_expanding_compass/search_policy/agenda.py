"""Traverse a family using a generated order on the live frontier of possible restrictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from collections import deque
from functools import lru_cache

from lineage import WIDTH, bits, check, ident, span
from compose import collect, combine, minimal
from views import Exhausted, rotations


def bank(omitted, tags):
    k = 0
    while omitted:
        bit = omitted & -omitted
        k ^= tags[bit.bit_length()-1]
        omitted ^= bit
    return k


@lru_cache(None)
def orbit(pattern):
    return tuple(rotations(pattern))


class Reader:
    """The search side sees public tags, a ticket balance and a query function."""
    def __init__(self, tags, budget, buy):
        self.tags = tags
        self.full = (1 << len(tags))-1
        self.left = budget
        self.buy = buy
        self.memo = {}
        self.trace = []
        self.forecast = None
        self.blocked = False

    def view(self, mask):
        if mask in self.memo:
            return self.memo[mask]
        v = self.buy(mask)
        cost, u, d = v
        check(not self.blocked and 0 <= cost <= self.left, "Invalid charge")
        self.left -= cost
        self.trace.append((mask, cost, u, d, self.forecast))
        if u is None:
            self.blocked = True
            raise Exhausted
        check(0 <= d <= 9 and mask & u == u, "Invalid support")
        self.memo[mask] = u, d
        return u, d


def agenda(reader, pattern, policy):
    """Synthesize a traversal. The learner orders the competing expansions."""
    root, dim = reader.view(reader.full)
    if dim <= 1:
        return dim, [root] if dim else []
    predicted, order = policy
    slow = int(reader.trace[0][1] == 5)
    queues = [deque() for _ in range(16)]
    known, opened, pending = [], set(), set()

    def expand(u, d):
        if u in opened:
            return
        opened.add(u)
        if d == 1:
            if span(known+[u]) > len(known):
                known.append(u)
            return
        for window in orbit(pattern):
            q = u & window
            if q == u or q in pending or q in reader.memo:
                continue
            pending.add(q)
            tag = bank(reader.full ^ q, reader.tags)
            guess = predicted >> (8*slow+tag) & 1
            queues[2*(d-2)+guess].append(q)

    expand(root, dim)
    try:
        while len(known) < dim:
            for slot in order:
                bucket = queues[slot]
                if not bucket:
                    continue
                q = bucket.popleft()
                lower = 1+slot//2
                # Include combinations of known words. Project the known
                # basis outside q. Its nullity counts independent directions
                # inside q, without inspecting any hidden response.
                if len(known) >= lower and len(known)-span([x & ~q for x in known]) == lower:
                    break
                reader.forecast = slot % 2
                u, d = reader.view(q)
                check(d == lower, "Not an aperture restriction")
                expand(u, d)
                break
            else:
                break
    except Exhausted:
        pass
    return dim, known


def search(reader, pattern, policy):
    if policy is None:
        d, leaves, _ = collect(reader, pattern)
        return d, leaves
    return agenda(reader, pattern, policy)


def publish(d, leaves, code, n):
    check(span(leaves) == len(leaves) <= d, "Dependent leaves")
    if len(leaves) != d:
        return dict(status="unknown", family=[], words=[])
    generated = []
    for leaf in leaves:
        generated += [leaf]+[combine(code, w, leaf, n) for w in generated]
    check(0 not in generated and len(set(generated))+1 == 1 << d, "Incomplete closure")
    family = minimal(generated)
    words = [list(bits(w)) for w in family if w.bit_count() <= WIDTH]
    return dict(status="witness" if words else "absent", family=family, words=words,
                census=ident(sorted(generated)))


def read(reader, pattern, code, policy):
    d, leaves = search(reader, pattern, policy)
    return dict(publish(d, leaves, code, len(reader.tags)), leaves=leaves, dim=d,
                balance=reader.left, denied=reader.blocked, trace=reader.trace)

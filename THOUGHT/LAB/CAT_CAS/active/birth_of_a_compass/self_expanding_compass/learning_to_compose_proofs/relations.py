"""Finite supply of experiments. Each one offers generators, not outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: a dimension, presentation of addition and random seeds
VERIFICATION INPUTS: independent checking of certificates and new candidate families
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from dataclasses import dataclass
from random import Random


def need(test, msg):
    if not test:
        raise ValueError(msg)


def plus(x, y, q=0):
    return (x + y) % q if q else x ^ y


def combine(x, y, q=0):
    return tuple(plus(a, b, q) for a, b in zip(x, y, strict=True))


def inverse(row, q=0):
    return tuple((-x) % q for x in row) if q else row


def stream(gens, q=0, only_basis=False):
    # A binary subset experiment. For other groups only 0/1 coefficients
    # are offered. No inference that this exhausts a nonbinary group.
    seen = []
    for x in gens:
        yield x, False
        if not only_basis:
            lifted = []
            for y in seen:
                z = combine(x, y, q)
                yield z, True
                lifted.append(z)
            seen.extend(lifted)
            seen.append(x)


def basis(values):
    rows = {}
    for x in values:
        while x:
            i = x.bit_length()
            if i not in rows:
                rows[i] = x
                break
            x ^= rows[i]
    return list(rows.values())


def parts(w, m):
    tail = tuple((w >> (m*i)) & ((1 << m)-1) for i in range(m))
    head = 0
    for x in tail:
        head ^= x
    return (head,) + tail


def pack_word(row, m):
    return sum(x << (i*m) for i, x in enumerate(row[1:]))


def binary(rng, m, d, arity):
    # Restrict a random experiment to a random coordinate face.
    # Its visible generators can have a very different distribution
    # from a uniform sample of the full relation space.
    positions = rng.sample(range(m+1), arity)
    words = []
    while len(words) < min(d, m*(arity-1)):
        slot = [0]*(m+1)
        for j in positions[1:]:
            slot[j] = rng.randrange(1 << m)
            slot[positions[0]] ^= slot[j]
        x = pack_word(slot, m)
        if len(basis(words+[x])) > len(words):
            words.append(x)
    return [parts(w, m) for w in words]


def valid(row, q=0):
    """Literal zero-sum certificate. Enumerate proper nonempty subsets
    modulo complementation. Every offered row must sum to zero.
    """
    used = [x for x in row if x]
    total = 0
    for x in used:
        total = plus(x, total, q)
    need(total == 0, "not a relation")
    if not used:
        return False, 1
    seen = [0]
    count = 0
    for x in used[1:]:
        out = []
        for y in seen:
            count += 1
            z = plus(x, y, q)
            if not z:
                return False, count
            out.append(z)
        seen.extend(out)
    return True, count


@dataclass
class Panel:
    offers: list
    truth: list
    q: int
    cert: object
    name: str
    key: object = None

    def bill(self, known):
        return sum(bool(known.intersection(t)) for t in self.truth)


def shift_cert(row):
    ok, price = valid(row)
    return (sum(bool(x) for x in row) if ok else None), price


def shift_truth(gens):
    # Independent necessary obstruction, by dimension of the nonzero columns.
    return {len(v) for row, _ in stream(gens) if
            (v := [x for x in row if x]) and len(basis(v)) == len(v)-1}


def shifts(m, seed):
    r = Random(seed)
    offers = [binary(r, m, r.randint(2, min(8, m*m)), r.randint(2, m+1))
              for _ in range(8)]
    # Small test kernels force different classes to carry different value.
    fresh = [binary(r, m, r.randint(1, 3), r.randint(2, m+1)) for _ in range(48)]
    return Panel(offers, [shift_truth(g) for g in fresh], 0, shift_cert, "shift"+str(m))

"""Reversible ring with opaque phase sensing and a fixed simulated cost per program.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "blind_geometry"))
from world import Tape, check as require, paired

DATA = tuple(range(16))


def turns(value, p):
    for _ in range(p):
        yield value
        value = (value >> 1) | ((value & 1) << (p-1))


def rank(value, p):
    pivots = {}
    for row in turns(value, p):
        while row:
            key = row.bit_length()-1
            if key not in pivots:
                pivots[key] = row
                break
            row ^= pivots[key]
    return len(pivots)


def sample(p, height, rng):
    if height is None:
        return rng.randrange(1, (1 << p)-1)
    require(0 <= height < p, "Invalid stratum")
    if not height:
        return (1 << p)-1
    half = p//2
    if height < half:
        a = b = sample(half, height, rng)
    else:
        a = rng.getrandbits(half)
        b = a ^ sample(half, height-half, rng)
    return a | (b << half)


class Ring:
    """Pack cursor, advance control, spectator and target in one byte.
    The untouched fourth bit lives in a separate immutable side column.
    """

    def __init__(self, p, f, seed, sealed=False):
        require(p in (8, 16, 32) and 0 < f < (1 << p)-1, "Bad ring")
        self.p, self.f, self.seed = p, f, seed
        rng = Random(seed)
        self.ports = rng.sample(range(4), 4)
        source, target, spare, fourth = self.ports
        self.target = target
        self.u = [(x >> fourth) & 1 for x in DATA]
        self.low = [((((x >> source) & 1) ^ (sealed and self.u[x])) << 2) |
                    (((x >> spare) & 1) << 1) | ((x >> target) & 1) for x in DATA]
        decode = {(self.u[x], self.low[x]): x for x in DATA}
        self.read_byte = [bytes(decode[u, z & 7] for z in range(256)) for u in (0, 1)]
        size = 8*p
        advance = bytes((z + 8*((z >> 2) & 1)) % size for z in range(size))
        read = bytes(z ^ ((f >> (z >> 3)) & 1) for z in range(size))
        fill = bytes(z ^ 2 for z in range(size))
        ops = [advance, read, fill]
        rng.shuffle(ops)
        self.buttons = (0, 1, 2)
        self.ops, self.inverse = [], []
        for op in ops:
            require(len(set(op)) == size, "Irreversible button")
            inv = bytearray(size)
            for z, y in enumerate(op):
                inv[y] = z
            self.ops.append(op + bytes(range(size, 256)))
            self.inverse.append(bytes(inv) + bytes(range(size, 256)))
        keys = sorted({paired(x, 4) for x in DATA})
        self.tape = Tape(4, dict(zip(keys, rng.sample(range(1 << 48), 8), strict=True)))
        self.bank = tuple(rng.sample(DATA, 10))
        self.pre, self.post, self.log = sha256(), sha256(), sha256()
        self.calls, self.presses = Counter(), Counter()
        self.cache = {}

    def old(self, xs, tag):
        return tuple(self.tape.read(x, DATA, tag) for x in xs)

    def run(self, xs, word, tag):
        # Execute every starting cursor in parallel with byte permutations.
        n = self.p
        side = bytes(self.u[x] for x in xs)
        before = bytes((r << 3) | self.low[x] for x in xs for r in range(n))
        tape = before
        for b in word:
            tape = tape.translate(self.ops[b])
        sample_bytes = tape
        clean, rows = True, []
        for i, u in enumerate(side):
            row = tape[i*n:(i+1)*n]
            clean &= all((z >> 3) == r for r, z in enumerate(row))
            rows.append(row.translate(self.read_byte[u]))
        tokens = tuple(frozenset(self.old(row, tag)) for row in rows)
        for b in reversed(word):
            tape = tape.translate(self.inverse[b])
        require(tape == before, "Failed to restore data or cursor")
        self.pre.update(side + before)
        self.post.update(side + tape)
        self.log.update(bytes(word) + sample_bytes)
        self.calls[tag] += len(tape)
        self.presses[tag] += len(tape)*2*len(word)
        return (clean, tokens), rows

    def probe(self, word):
        if word not in self.cache:
            self.cache[word] = self.run(self.bank, word, "fit")[0]
        return self.cache[word]

    def validate(self, word):
        (clean, tokens), rows = self.run(DATA, word, "verification")
        old = self.old(DATA, "verification")
        pure = all(len(set(row)) == 1 for row in rows)
        joint = len(set(zip(old, tokens, strict=True)))
        return clean and pure and joint == len(DATA)

    def check_buttons(self, sealed):
        broken = 0
        for op in self.ops:
            symmetric = True
            for x in range(8):
                for r in range(self.p):
                    u, v = self.u[x], self.u[x ^ 15]
                    a = op[(r << 3) | self.low[x]]
                    b = op[(r << 3) | self.low[x ^ 15]]
                    y, z = self.read_byte[u][a], self.read_byte[v][b]
                    require(y ^ z == 15, "One button already splits a pair")
                    symmetric &= (a >> 3) == (b >> 3)
            broken += not symmetric
        require(broken == int(not sealed), "Symmetry mismatch")

    def audit(self):
        require(self.pre.digest() == self.post.digest(), "Restoration audit failed")
        return dict(pre=self.pre.hexdigest(), post=self.post.hexdigest(),
                    records=self.log.hexdigest(), trials=dict(self.calls),
                    presses=dict(self.presses), tape=self.tape.receipt())

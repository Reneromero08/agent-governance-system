"""Hidden wiring, anonymous probes and an audit of reversible operations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

# Keep this experiment first. Both directories have an entry point named run.
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "blind_geometry"))
from world import Tape, check as require, paired

STATES = tuple(range(16))


def button(mask, destination, size):
    """XOR one target with the parity of a nonempty mask, or flip it."""
    require(not mask & (1 << destination), "Target also in control")
    return bytes(z ^ (1 << destination) if not mask or (z & mask).bit_count() % 2 else z
                 for z in range(size))


class Device:
    def __init__(self, k, seed, sealed=False):
        require(k in (1, 2, 3), "Unsupported wiring")
        rng = Random(seed)
        self.seed, self.k = seed, k
        self.dirts = range(1 << k)
        self.s, self.t, self.u = rng.sample(range(4), 3)
        source = (1 << self.s) | ((1 << self.u) if sealed else 0)
        wires = [(source, 4)]
        wires.extend((1 << (3+i), 4+i) for i in range(1, k))
        wires.append((1 << (3+k), self.t))
        wires.extend((0, j) for j in rng.sample(range(4), 5-k))
        rng.shuffle(wires)
        self.wires = wires
        self.ops = tuple(button(m, j, 16 << k) for m, j in wires)
        self.buttons = tuple(range(len(self.ops)))
        values = sorted({paired(x, 4) for x in STATES})
        codes = rng.sample(range(1 << 48), len(values))
        self.tape = Tape(4, dict(zip(values, codes, strict=True)))
        self.bank = rng.sample(STATES, 10)
        self.pre, self.post = sha256(), sha256()
        self.transcript = sha256()
        self.trials, self.presses = Counter(), Counter()
        self.disturbed = 0

    def old(self, x, tag):
        return self.tape.read(x, STATES, tag)

    def basis(self, tag):
        return tuple(self.old(x, tag) for x in self.bank)

    def trial(self, x, r, word, tag):
        # One packed byte. The row returned to search never includes the byte.
        start = x | (r << 4)
        z, changed = start, False
        for b in word:
            z = self.ops[b][z]
            changed |= (z >> 4) != r
        at_read = z
        token = self.old(z & 15, tag)
        for b in reversed(word):
            z = self.ops[b][z]
        require(z == start, "Inverse failed to restore input")
        self.pre.update(bytes([start]))
        self.post.update(bytes([z]))
        self.disturbed += changed
        self.trials[tag] += 1
        self.presses[tag] += 2*len(word)
        return token, at_read

    def probe(self, word, tag):
        clean, rows = True, []
        for x in self.bank:
            outputs = set()
            for r in self.dirts:
                token, z = self.trial(x, r, word, tag)
                outputs.add(token)
                clean &= (z >> 4) == r
            rows.append(frozenset(outputs))
        record = (tag, word, clean, [sorted(row) for row in rows])
        self.transcript.update(repr(record).encode("ascii"))
        return clean, tuple(rows)

    def primitives(self):
        # Independent evaluator. Contrast identical readings with full symmetry.
        splits = asymmetric = 0
        for op in self.ops:
            respects = True
            for z, y in enumerate(op):
                require(op[y] == z, "Button was not self-inverse")
                opposite = op[z ^ 15]
                respects &= opposite == (y ^ 15)
                if (z & 15) < 8:
                    splits += paired(y & 15, 4) != paired(opposite & 15, 4)
            asymmetric += not respects
        return dict(split_pairs=splits, asymmetric_buttons=asymmetric)

    def validate(self, word):
        if word is None:
            return dict(valid=False, classes=0, exact_relay=False)
        keys, clean, pure, exact = set(), True, True, True
        for x in STATES:
            old = self.old(x, "validation")
            data = set()
            for r in self.dirts:
                token, z = self.trial(x, r, word, "validation")
                clean &= (z >> 4) == r
                data.add(z & 15)
                keys.add((old, token))
            pure &= len(data) == 1
            exact &= data == {x ^ (((x >> self.s) & 1) << self.t)}
        return dict(valid=clean and pure and len(keys) == 16, classes=len(keys),
                    clean=clean, pure=pure, exact_relay=exact)

    def audit(self):
        require(self.pre.digest() == self.post.digest(), "Uncompute hashes differ")
        return dict(pre=self.pre.hexdigest(), post=self.post.hexdigest(),
                    transcript=self.transcript.hexdigest(), trials=dict(self.trials),
                    presses=dict(self.presses), disturbed=self.disturbed, tape=self.tape.receipt())

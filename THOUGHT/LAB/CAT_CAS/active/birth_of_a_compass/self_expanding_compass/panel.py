"""Simulate secret wiring. The reader receives calibration contrasts and anonymous tokens only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from hashlib import sha256
from itertools import combinations
from random import Random

from ledger import canonical, check, legal, residual


def edges(size):
    if size == 4:
        return list(combinations(range(4), 2))
    if size in (6, 8):
        return [(i, j) for i in range(size//2) for j in range(size//2, size)]
    check(size == 10, "Unknown panel family")
    return ([(i, (i+1) % 5) for i in range(5)] +
            [(5+i, 5+(i+2) % 5) for i in range(5)] + [(i, i+5) for i in range(5)])


def parity(x):
    return x.bit_count() & 1


class Panel:
    def __init__(self, size, seed, public_bits, sealed=False):
        rng = Random(seed)
        self.size = size
        axes = rng.sample(range(4), 4)
        self.public = [(1 << axes[j]) | (1 << axes[j+1]) for j in range(public_bits)]
        offsets = [rng.randrange(16) for _ in range(size)]
        lines = rng.sample(range(size), size)
        self.wires = []
        for a, b in edges(size):
            u, v = lines[a], lines[b]
            mask = rng.randrange(16)
            if sealed:
                mask = offsets[u] ^ offsets[v]
                for row in self.public:
                    if rng.randrange(2):
                        mask ^= row
            self.wires.append((mask, (1 << u) | (1 << v)))
        rng.shuffle(self.wires)
        self.pilots = rng.sample(range(16), 12)
        self.tokens = rng.sample(range(1 << 32), 2**public_bits)
        self.dirt = Random(seed+5000000)
        self.totals = dict(shots=0, pulses=0, changed=0)
        self.pre, self.post = sha256(), sha256()

    def token(self, x):
        return self.tokens[sum(parity(x & m) << j for j, m in enumerate(self.public))]

    def shot(self, x, word, r):
        # The borrowed phase bit b is arbitrary. A separate clean meter
        # samples the relative phase and is uncomputed after copying out.
        b = self.dirt.getrandbits(1)
        before = bytes((x, b, 0))+r.to_bytes(2, "little")
        self.pre.update(before)
        meter = 0
        for step in range(2):
            meter ^= b
            for i in word:
                signal, dirt = self.wires[i]
                b ^= parity(x & signal) ^ parity(r & dirt)
            meter ^= b
            for i in reversed(word):
                signal, dirt = self.wires[i]
                b ^= parity(x & signal) ^ parity(r & dirt)
            if not step:
                out = meter
                self.totals["changed"] += int(out != 0)
        after = bytes((x, b, meter))+r.to_bytes(2, "little")
        self.post.update(after)
        check(before == after, "Dirty tape failed to return")
        self.totals["shots"] += 1
        self.totals["pulses"] += 4*len(word)
        return out

    def survey(self):
        # Fixed preparation, paired flips. The observer gets no absolute phase.
        response = []
        for i in range(len(self.wires)):
            r = self.dirt.getrandbits(self.size)
            base = self.shot(self.pilots[0], [i], r)
            bits = 0
            for k in range(self.size):
                r ^= 1 << k
                bits |= (base ^ self.shot(self.pilots[0], [i], r)) << k
                r ^= 1 << k
            response.append(bits)
        return dict(lines=self.size, response=response,
                    public=canonical(self.token(x) for x in self.pilots))

    def measure(self, word):
        legal(word, len(self.wires))
        repeats = []
        for _ in range(2):
            repeats.append(sum(self.shot(x, word, self.dirt.getrandbits(self.size)) << j
                               for j, x in enumerate(self.pilots)))
        return repeats

    def receipt(self):
        check(self.pre.digest() == self.post.digest(), "Loan receipt")
        return dict(**self.totals, before=self.pre.hexdigest(), after=self.post.hexdigest())


def training_observations():
    # Different devices, program order and loans from the challenge.
    rng = Random(84111)
    data, receipts = [], []
    for i in range(24):
        lab = Panel(4, 431000+i, 1+i % 3)
        obs = lab.survey()
        for subset in rng.sample(list(combinations(range(6), 3)), 12):
            word = rng.sample(subset, 3)
            repeats = lab.measure(word)
            stable = not residual(obs["response"], word) and repeats[0] == repeats[1]
            data.append((obs, word, repeats[0] if stable else None))
        receipts.append(lab.receipt())
    return data, receipts

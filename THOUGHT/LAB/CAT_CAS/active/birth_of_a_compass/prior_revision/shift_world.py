"""Generate coupled observations and balanced transfer tasks on the previous Lab tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import replace
from functools import reduce
from operator import xor
from pathlib import Path
import sys

import numpy as np

from beliefs import MASK, SITES, translations

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "language_growth"
sys.path.insert(1, str(PREV))
from grow import RECORDS as ARCHIVE, ORIGINAL_LOG, digest, encode, sources as earlier_sources
from repair_world import Bench, bits, require
from language import grow, readings

STREAMS, TRAIN, LENGTH = 16, 16, 96
ARMS = ("stationary", "switch", "unstructured", "matched")


def plan(stream):
    rng = np.random.default_rng(810000000+stream)
    a = int(rng.integers(96))
    b = int(rng.choice([h for h in range(96) if h//32 != a//32]))
    return dict(a=a, b=b, start=int(rng.integers(32, 40)), back=int(rng.integers(60, 68)))


def word(rng):
    return sum(1 << int(i) for i in rng.choice(16, size=8, replace=False))


def signature(w):
    return reduce(xor, (i for i in SITES if w >> i & 1), 0)


def experiment(stream, i):
    rng = np.random.default_rng(820000000 + 1000*stream + i)
    q = int(rng.integers(16))
    while True:
        faces = [word(rng) for _ in range(3)]
        if len({0, *(signature(w) for w in faces)}) != 4:
            continue
        first = sum(w << (16*k) for k, w in enumerate(faces))
        # Evaluator derives copies by mapping each positive input to its image.
        library = []
        for face in faces:
            for d in SITES:
                image = sum(1 << (j ^ d) for j in SITES if face >> j & 1)
                library.extend((image, MASK-image))
        if len(set(library)) == 96:
            require(tuple(library) == translations(first), "Rule enumeration differs")
            return first, library, q, word(rng), rng


def counterpart(rng, same, avoid):
    # Matched negative control only. Never used to define a positive task.
    opposite = same
    for bit in (0, 1):
        options = [i for i in SITES if i != avoid and (same >> i & 1) == bit]
        opposite ^= sum(1 << int(j) for j in rng.choice(options, size=4, replace=False))
    require(opposite.bit_count() == 8 and (opposite ^ same).bit_count() == 8
            and not (opposite ^ same) >> avoid & 1, "Bad paired control")
    return opposite


def least_degree(public, old):
    fit = grow([(z, (public ^ old) >> z & 1) for z in range(48)])
    return ((old ^ readings(fit["poly"])) >> 48) & MASK, fit["order"]


def project(table, chart):
    return sum(((table >> x) & 1) << z for z, x in enumerate(chart))


class Panel:
    def __init__(self, outcomes, truth):
        self.outcomes = outcomes
        self.truth = truth

    def buyer(self):
        spent = False

        def buy(j):
            nonlocal spent
            if spent or j not in SITES:
                raise ValueError("Only one valid test per sensor")
            spent = True
            return self.outcomes[self.truth >> j & 1][48+j]
        return buy


class Source:
    def __init__(self, original, archive):
        b = Bench(original)
        self.old = int(archive["old"], 16)
        self.words = archive["native"]
        self.initial = project(self.old, self.words)
        i = archive["index"]
        self.phase = b.phase
        require(self.old == b.target(0) and self.initial.bit_count() == 32 and
                signature6(self.initial) == 0 and tuple(self.words) == b.words and
                i == original["index"], "Archive mismatch")
        lab = self.lab = b.lab
        self.seed = 900000000+10000*i
        lab.seed = self.seed
        lab.tape.w = replace(lab.tape.w, seed=self.seed)
        lab.packet_loan = np.random.default_rng(self.seed+61)
        self.flip = b.flip

    def sample(self, stream):
        # Compare both counterfactual signs with identical drift and emission index.
        # With unchanged familiar packets the only effect is to swap successor pools.
        lab = self.lab
        offset = 100+10*stream
        starts = np.repeat(np.asarray(self.words, dtype=np.uint8), 256)
        reference = lab.conditional(0, offset, starts)
        zero, one = lab.sensors[0].pool[0]
        exchange = np.arange(256, dtype=np.uint8)
        exchange[zero], exchange[one] = one, zero
        opposite = lab.read(exchange[reference])
        read = bits(self.old)
        require(np.array_equal(read[opposite] ^ read[reference], np.ones_like(reference)),
                "Side-pairing failure")
        # Orient both worlds by the inherited familiar partition.
        on_zero = np.where(read[starts], opposite, reference)
        on_one = np.where(read[starts], reference, opposite)
        return tuple(read[panel].reshape(64, 256).sum(axis=1).tolist() for panel in (on_zero, on_one))

    def receipt(self):
        log = self.lab.receipt()
        offsets = self.lab.randomness | self.lab.tape.used
        require(61 not in offsets, "Loan key reused")
        return dict(**log, seed=self.seed, phase=self.phase, streams=sorted(offsets | {61}))


def signature6(table):
    return reduce(xor, (i for i in range(64) if table >> i & 1), 0)

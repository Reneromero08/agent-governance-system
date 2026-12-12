"""Record one successful signed translation and check it independently after loss of trust.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blind.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "adaptive_memory"
sys.path.insert(0, str(PREV))
from retention import (DEN, UNIT, EMPTY, Face, align, digest, encode, journal, library,
                       seal, sources, update, weight)

MODEL = PREV / "policy.json"
PIN = "6535e5daedee9b6ec0fcb32a924d67ac4d29beb973e23f8cbe1ff548d4ffe067"
METHODS = ("recall", "parent", "map", "swapped", "always", "three", "seven")
LIMITS = dict(recall=5, swapped=5, always=0, three=3, seven=7)


def frozen_policy():
    policy = json.loads(MODEL.read_bytes())
    if digest(MODEL) != PIN or any(policy[k] != v for k, v in sources().items()):
        raise ValueError("Changed foreground policy")
    return tuple(policy["table"])


def apply_rule(h, public):
    """Read only the remembered face and transform it by the stored signed XOR."""
    if not 0 <= h < 96 or not 0 <= public < 1 << 48:
        raise ValueError("Invalid rule or public panel")
    start = (h//32)*16
    shift = (h//2) % 16
    return sum((((public >> (start+(j ^ shift))) & 1) ^ (h & 1)) << j for j in range(16))


@dataclass(frozen=True)
class Validator:
    rule: int
    run: int = 0

    def read(self, public, site, bit):
        hit = (apply_rule(self.rule, public) >> site & 1) == bit
        return Validator(self.rule, self.run+1 if hit else 0)


@dataclass
class Store:
    candidate: int = -1
    high: int = 0
    rule: int = -1
    low: int = 0
    validator: Validator | None = None
    swapped: Validator | None = None

    def update(self, posterior, ref, next_weight, public, j, y):
        # The two validators get no further access to the live weights.
        if self.validator is not None:
            self.validator = self.validator.read(public, j, y)
            self.swapped = self.swapped.read(public, j, y)
            return
        z = sum(posterior)
        if self.rule < 0:
            winner = max(range(96), key=posterior.__getitem__)
            good = winner != ref and 10*posterior[winner] >= 9*z
            if good:
                self.high = self.high+1 if winner == self.candidate else 1
                self.candidate = winner
                if self.high == 3:
                    self.rule = winner
            else:
                self.high, self.candidate = 0, -1
            return
        self.low = self.low+1 if 5*posterior[self.rule] <= z else 0
        if self.low >= 3 and 2*next_weight <= UNIT:
            self.validator = Validator(self.rule)
            self.swapped = Validator(self.rule ^ 2)


@dataclass(frozen=True)
class Issue:
    public: int
    ref: int
    h: int
    run: int
    swapped: int
    top80: int
    mass: int
    low: bool
    w: int
    parent: tuple
    full: tuple

    def log(self):
        return [self.ref, self.h, self.run, self.swapped, self.top80, self.mass, int(self.low), self.w]

    def active(self, name):
        return name in LIMITS and (self.swapped if name == "swapped" else self.run) >= LIMITS[name]

    def forecast(self, name):
        if name not in METHODS:
            raise ValueError("Unknown comparator")
        if self.active(name):
            h = self.h ^ 2 if name == "swapped" else self.h
            word = apply_rule(h, self.public)
            return tuple(DEN*((word >> j) & 1) for j in range(16))
        return self.full if name == "map" else self.parent


def player(table):
    """The generator returns a prediction before accepting the next paid pair."""
    warm = library.BASE
    for _ in range(16):
        public, j, y = yield
        warm = library.Rules(public).update(warm, j, y)
    ref = library.reference(warm)
    post = library.initialize("partial", warm)
    state, slot = EMPTY, Store()
    while True:
        public = yield
        rules = library.Rules(public)
        current = rules.forecast("partial", post, ref)
        anchor = rules.words[ref]
        p = align(current.prediction, anchor)
        m = sum(p)//16
        delta = tuple(v-m for v in p)
        face = Face(anchor, m, delta, sum(v*v for v in delta))
        w = weight(state)
        def ones(u):
            return tuple(v if anchor >> k & 1 else DEN-v for k, v in enumerate(face.predict(u)))
        z = sum(post)
        mass = post[slot.rule] if slot.rule >= 0 else 0
        winner = max(range(96), key=post.__getitem__)
        top = winner if 5*post[winner] >= 4*z else -1
        issue = Issue(public, ref, slot.rule, slot.validator.run if slot.validator else -1,
                      slot.swapped.run if slot.swapped else -1, top,
                      (2*mass*10**9+z)//(2*z) if slot.rule >= 0 else -1,
                      slot.rule >= 0 and 5*mass <= z, w, ones(w), ones(UNIT))
        j, y = yield issue
        _, _, v, gain, label = face.evidence(j, y)
        state = update(state, table[label], gain, v)
        post = rules.update(current.weights, j, y, mode="partial", ref=ref)
        slot.update(post, ref, weight(state), public, j, y)

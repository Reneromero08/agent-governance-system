"""Predict a face and update retained evidence from exactly one subsequent answer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib import compass_beliefs as library
from CAT_CAS._lib.compass_replay import encode, journal
sys.path.insert(0, str(HERE.parent / "online_map"))
from shrinkage import AREA, T, UNIT, align

RIDGE = AREA//16
METHODS = ("learned", "delayed", *(f"r{k}" for k in range(17)), "flat", "half", "full")
DEN = T*UNIT


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def seal(path, content, write):
    if write and not path.exists():
        with path.open("xb") as out:
            out.write(content)
    if path.read_bytes() != content:
        raise ValueError(f"Replay differs for {path.name}")


def sources():
    return dict(tracker=digest(library.__file__), selector=digest(HERE / "retention.py"),
                alignment=digest(HERE.parent / "online_map/shrinkage.py"))


def band(g):
    return int(g >= -AREA//4)+int(g >= 0)+int(g >= AREA//8)


@dataclass(frozen=True)
class Face:
    anchor: int
    mean: int
    delta: tuple
    variance: int

    def evidence(self, j, bit):
        if j not in range(16) or bit not in (0, 1):
            raise ValueError("One valid purchase required")
        x = int(bit == (self.anchor >> j & 1))
        a, d = self.mean-T*x, self.delta[j]
        gain = 16*(a*a-(a+d)**2)
        return UNIT*a, d, self.variance, gain, band(gain)

    def predict(self, w):
        return [self.mean*UNIT+w*d for d in self.delta]


def observer():
    warm = library.BASE
    for _ in range(16):
        rules, j, bit = yield
        warm = rules.update(warm, j, bit)
    ref = library.reference(warm)
    weights = library.initialize("partial", warm)
    while True:
        rules = yield
        issued = rules.forecast("partial", weights, ref)
        anchor = rules.words[ref]
        p = align(issued.prediction, anchor)
        m = sum(p)//16
        delta = tuple(value-m for value in p)
        j, bit = yield Face(anchor, m, delta, sum(d*d for d in delta))
        weights = rules.update(issued.weights, j, bit, mode="partial", ref=ref)


def histories(raw, size):
    """Split the paid journal into independent observers behind a send/receive boundary."""
    rows = iter(map(json.loads, raw.splitlines()))
    for _ in range(32):
        players = [observer() for _ in range(size)]
        for p in players:
            next(p)
        for _ in range(16):
            public, ((site, bit),) = next(rows)
            rules = library.Rules(public)
            for p in players:
                p.send((rules, site, bit))
        for i in range(80):
            public, answers = next(rows)
            rules = library.Rules(public)
            for col, (player, answer) in enumerate(zip(players, answers, strict=True)):
                face = player.send(rules)
                yield i, col, face, answer
                player.send(answer)
    if next(rows, None) is not None:
        raise ValueError("Extra paid evidence")


# State (G, D, z) represents totals divided by z*AREA. k is in sixteenths.
EMPTY = (0, 0, 1)


def weight(state):
    g, d, z = state
    ridge = d + RIDGE*z
    if g <= -ridge:
        return 0
    if g >= ridge:
        return UNIT
    return ((g+ridge)*UNIT+ridge)//(2*ridge)


def update(state, k, gain, variance):
    g, d, z = state
    if not k:
        return gain, variance, 1
    z *= 16
    return k*g+z*gain, k*d+z*variance, z


class Bank:
    """All estimators see one common forecast and then one common observation."""

    def __init__(self, table):
        self.table = table
        self.lag = 12
        self.memory = [EMPTY]*19

    def issue(self):
        return [weight(st) for st in self.memory] + [0, UNIT//2, UNIT]

    def observe(self, evidence):
        _, _, variance, gain, label = evidence
        now = self.table[label]
        rates = [now, self.lag, *range(17)]
        self.memory = [update(st, k, gain, variance) for st, k in zip(self.memory, rates, strict=True)]
        self.lag = now
        return now

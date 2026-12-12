"""FRAME: calibration. Forecast from public panels and past purchases only.

The archive holds one signed translation. The foreground retains the full
partial-trust distribution. No schedules, evaluator labels or files enter here.
"""
from dataclasses import dataclass
from fractions import Fraction

from . import compass_beliefs as beliefs
from .compass_map import AREA, DENOM, SCALE, UNIT, History, aligned, nearest


METHODS = ("recall", "parent", "map", "swapped", "always", "three", "seven")
THRESHOLDS = {"recall": 5, "swapped": 5, "always": 0, "three": 3, "seven": 7}
RULES = range(beliefs.SIGNED)


def _active(method, hits, swapped):
    return method in THRESHOLDS and (swapped if method == "swapped" else hits) >= THRESHOLDS[method]


@dataclass
class Archive:
    rule: int = -1
    candidate: int = -1
    consecutive: int = 0
    hits: int = -1
    swapped: int = -1

    def observe(self, posterior, ref, weight, words, site, bit):
        if self.hits >= 0:
            # After retirement, only the purchased bit can affect the two runs.
            def matched(h):
                return (words[h] >> site & 1) == bit
            self.hits = self.hits + 1 if matched(self.rule) else 0
            self.swapped = self.swapped + 1 if matched(self.rule ^ 2) else 0
            return
        total = sum(posterior)
        if self.rule == -1:
            best = max(RULES, key=posterior.__getitem__)
            if best == ref or 10 * posterior[best] < 9 * total:
                self.consecutive = 0
                return
            self.consecutive = self.consecutive + 1 if best == self.candidate else 1
            self.candidate = best
            if self.consecutive == 3:
                self.rule, self.consecutive = best, 0
        else:
            weak = 5 * posterior[self.rule] <= total
            self.consecutive = self.consecutive + 1 if weak else 0
            if self.consecutive >= 3 and 2 * weight <= UNIT:
                self.hits = self.swapped = 0


@dataclass(frozen=True, slots=True)
class Prediction:
    ref: int
    rule: int
    hits: int
    swapped: int
    top: int
    mass: int
    weak: bool
    weight: int
    forecasts: tuple

    def log(self):
        return [self.ref, self.rule, self.hits, self.swapped, self.top, self.mass,
                int(self.weak), self.weight]

    def active(self, method):
        return _active(method, self.hits, self.swapped)


def _issue(ref, post, archive, weight, words, mean, delta):
    anchor = words[ref]

    def probabilities(w):
        values = (mean * UNIT + d * w for d in delta)
        return tuple(p if anchor >> j & 1 else DENOM - p for j, p in enumerate(values))

    parent = probabilities(weight)
    full = probabilities(UNIT)
    predictions = []
    for method in METHODS:
        if _active(method, archive.hits, archive.swapped):
            word = words[archive.rule ^ (2 if method == "swapped" else 0)]
            predictions.append(tuple(DENOM * (word >> j & 1) for j in beliefs.SITES))
        else:
            predictions.append(full if method == "map" else parent)

    total = sum(post)
    best = max(RULES, key=post.__getitem__)
    top = best if 5 * post[best] >= 4 * total else -1
    saved = archive.rule
    mass = -1 if saved < 0 else nearest(post[saved] * 10**9, total)
    weak = saved >= 0 and 5 * post[saved] <= total
    return Prediction(ref, saved, archive.hits, archive.swapped, top, mass, weak,
                      weight, tuple(predictions))


def observer(warm, table):
    """Send a public Rules object, receive a forecast, then send (site, bit)."""
    ref = beliefs.reference(warm)
    post = beliefs.initialize("partial", warm)
    rates = tuple(Fraction(k, 16) for k in table)
    memory, archive = History(), Archive()
    while True:
        rules = yield
        anchor = rules.words[ref]
        choice = rules.forecast("partial", post, ref)
        values = aligned(choice.prediction, anchor)
        mean = sum(values) // 16
        delta = tuple(p - mean for p in values)
        site, bit = yield _issue(ref, post, archive, memory.weight(), rules.words, mean, delta)
        post = rules.update(choice.weights, site, bit, mode="partial", ref=ref)
        error = mean - SCALE * int((anchor >> site & 1) == bit)
        gain = -16 * delta[site] * (2 * error + delta[site])
        band = sum(gain >= cut for cut in (-AREA // 4, 0, AREA // 8))
        memory = memory.add(gain, sum(d*d for d in delta), rates[band])
        archive.observe(post, ref, memory.weight(), rules.words, site, bit)

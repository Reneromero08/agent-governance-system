"""Empirical confidence learning from opaque panels and binary feedback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product


def signature(panel, pair, kind):
    """Read repeated-action traces. The public panel maps inputs to observations."""
    states = tuple(product((1, -1), repeat=4))
    move = dict(zip(states, panel, strict=True))
    i, j = pair
    now = states
    features = []
    for _ in range(8):
        now = tuple(move[s] for s in now)
        history = []
        for x, y in zip(states, now, strict=True):
            flips = sum(a != b for a, b in zip(x, y, strict=True))
            changed = int(x[i]*x[j] != y[i]*y[j])
            history.append((flips, changed))
        if kind == "B":
            features.append(tuple(sorted(Counter(history).items())))
        elif kind == "A":
            features.append(tuple(map(sum, zip(*history, strict=True))))
        elif kind == "blind":
            features.append(sum(h[0] for h in history))
        else:
            raise ValueError("Unknown observer")
    return tuple(features)


def infer(trials):
    """Estimate how decisive a reply is from repeated occurrences of that reply."""
    groups = defaultdict(Counter)
    for reply, yes in trials:
        groups[reply][yes] += 1
    mass = Counter()
    for counts in groups.values():
        n = sum(counts.values())
        mass[F(max(counts.values()), n)] += n
    return tuple(sorted((x, F(w, len(trials))) for x, w in mass.items()))


def average(histograms):
    total = Counter()
    for hist in histograms:
        total.update(dict(hist))
    return tuple(sorted((x, w/len(histograms)) for x, w in total.items()))


class Observer:
    def __init__(self, rows):
        cells = defaultdict(list)
        for feature, hist in rows:
            cells[feature].append(hist)
            cells[None].append(hist)
        self.table = {k: average(v) for k, v in cells.items()}

    def predict(self, key):
        return self.table.get(key, self.table[None])


def import_lessons(keys, lessons):
    """No target rewards or source-side identifiers."""
    return Observer(zip(keys, lessons, strict=True))


def rank(options, threshold):
    scores = [sum((w for c, w in h if c >= threshold), F(0)) for h in options]
    return 0 if scores[0] > scores[1] else 1 if scores[1] > scores[0] else 2

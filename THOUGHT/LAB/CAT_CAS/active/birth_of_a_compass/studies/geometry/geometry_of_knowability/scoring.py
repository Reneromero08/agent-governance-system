"""Held-out coverage and regret integrated exactly over all hidden frames.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from hashlib import sha256
from random import Random

from atlas import LEVELS, combine, mix, moments, require, tails, vector_text
from learner import rank

PAIRS = (("A", "B"), ("A", "A_to_B"), ("B", "B_to_A"),
         ("A", "shuffled_A_to_B"), ("B", "shuffled_B_to_A"))


def choose(x, y):
    return 0 if x > y else 1 if y > x else 2


def menu(rng, n):
    indices = rng.sample(range(n), 6)
    items = [(i, rng.randint(1, 9)) for i in indices]
    return items[:3], items[3:]


def score_menu(plans, test, predictions, atlas):
    real = [combine(atlas, Counter({test[i]: w for i, w in plan})) for plan in plans]
    coverage = [tails(p.hist) for p in real]
    target = list(zip(*coverage, strict=True))
    choices = dict(oracle=[choose(*row) for row in target], uniform=[2]*3,
                   signal=[choose(*(moments(p.hist)[0] for p in real))]*3,
                   certainty=[choose(*target[-1])]*3,
                   R=[choose(*(round(p.score, 12) for p in real))]*3,
                   best_fixed=[choose(*map(sum, coverage))]*3)
    for name, hists in predictions.items():
        options = [mix((w, hists[i]) for i, w in plan) for plan in plans]
        choices[name] = [rank(options, t) for t in LEVELS]
    return target, choices


class Scores:
    def __init__(self):
        self.menus = 0
        self.mass = Counter()
        self.agree = Counter()
        self.paired = Counter()
        self.ties = Counter()

    def add(self, target, choices):
        self.menus += 1
        for name, decisions in choices.items():
            for j, d in enumerate(decisions):
                self.mass[name, j] += sum(target[j])/2 if d == 2 else target[j][d]
                self.agree[name] += int(d == choices["oracle"][j])
                self.ties[name] += int(d == 2)
        for a, b in PAIRS:
            self.paired[a+" vs "+b] += sum(i == j for i, j in zip(choices[a], choices[b], strict=True))

    def export(self):
        n = self.menus*len(LEVELS)
        if not n:
            return dict(menus=0, decisions=0)
        result = {}
        ceiling = sum(self.mass["oracle", j] for j in range(3))/n
        for name in self.agree:
            means = [self.mass[name, j]/self.menus for j in range(3)]
            s = sum(means)/3
            require(s <= ceiling, "Above oracle")
            result[name] = dict(by_threshold=vector_text(means), coverage=str(s),
                regret=str(ceiling-s), coverage_pct=round(100*float(s), 6),
                oracle_choices=self.agree[name], ties=self.ties[name])
        return dict(menus=self.menus, decisions=n, policies=result,
                    identical_choices=dict(self.paired))


def evaluate(test, predictions, atlas):
    gold = [atlas[r].hist for r in test]
    profiles = {name: sum(p == a for p, a in zip(guess, gold, strict=True))
                for name, guess in predictions.items()}
    same = sum(p == q for p, q in zip(predictions["A"], predictions["B"], strict=True))
    require(len(test) == len(set(test)) == 96, "Holdout changed")
    rng = Random(31603)
    trace = sha256()
    overall, conflicts = Scores(), Scores()
    for _ in range(512):
        plans = menu(rng, len(test))
        target, choices = score_menu(plans, test, predictions, atlas)
        overall.add(target, choices)
        if {0, 1}.issubset(choices["oracle"]):
            conflicts.add(target, choices)
        trace.update(repr((plans, target, choices)).encode())
    return dict(profile_matches=profiles, observer_profile_agreement=same,
                trace_sha256=trace.hexdigest(), overall=overall.export(),
                reversals=conflicts.export())

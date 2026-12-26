"""Frozen selector training, transfer and adversarial change of question.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from random import Random

from independent import group
from observer import HEADS, choice, fit_rule, train
from panels import Bench, cycle_pair, feedback
from predict import forecast


def train_one(bench, seed):
    stream = Random(seed)
    examples, buttons, labels = [], set(), []
    for n, reps in ((4, 24), (6, 8)):
        for _ in range(reps):
            pair, (i, j, _) = cycle_pair(n, stream)
            panels = tuple(bench.calibrate(a).series((i, j)) for a in pair)
            rewards = tuple(feedback(a, (i, j)) for a in pair)
            examples.append((panels, rewards))
            buttons.update(pair)
            labels.append([pair, i, j, list(map(str, rewards))])
    model = train(examples)
    control = Random(31405)
    shuffled = [(s, v if control.randrange(2) else v[::-1]) for s, v in examples]
    details = dict(seed=seed, buttons=len(buttons), rule=model.rule.describe(),
                   anchors=model.anchors, labeled_sha256=sha256(json.dumps(labels).encode()).hexdigest())
    return (model, train(examples[:24]), fit_rule(examples, one_step=True),
            fit_rule(shuffled), buttons, details)


class Scores:
    def __init__(self):
        self.cases = 0
        self.false_zero = 0
        self.false_positive = 0
        self.mag_hits = Counter()
        self.mag_loss = Counter()
        self.correct = Counter()
        self.ties = Counter()
        self.agree = 0
        self.truth = Counter()

    def score(self, panels, targets, selectors, controls, small):
        self.cases += 1
        winners = {}
        for name, rule in controls.items():
            winners[name] = choice(rule.read(s)[1] for s in panels)
        for name, learner in selectors.items():
            winners[name] = choice(learner.predict(s)[1] for s in panels)
        best = choice(targets)
        self.agree += winners["A"] == winners["B"]
        for name, w in winners.items():
            self.correct[name] += 1 if best == 0 or best == w else 0.5 if w == 0 else 0
            self.ties[name] += int(w == 0)
        for series, goal in zip(panels, targets, strict=True):
            _, _, predictions = selectors["A"].predict(series)
            self.truth[str(goal)] += 1
            self.false_zero += int(predictions[-1] == 0 and goal > 0)
            self.false_positive += int(predictions[-1] > 0 and goal == 0)
            values = dict(zip(HEADS, predictions, strict=True))
            values["four_only"] = small.predict(series)[2][0]
            for name, p in values.items():
                error = abs(float(goal)-p)
                self.mag_hits[name] += int(error <= 1e-12)
                self.mag_loss[name] += error

    def report(self):
        return dict(pairs=self.cases, credit=dict(self.correct), ties=dict(self.ties),
                    agreement=self.agree, probability_trials=2*self.cases,
                    probability_matches=dict(self.mag_hits), truth=dict(self.truth),
                    mae={k: round(v/(2*self.cases), 12) for k, v in self.mag_loss.items()},
                    false_zero=self.false_zero, false_positive=self.false_positive)


def breadth(bench, model):
    counts = Counter()
    example = []
    for index, a in enumerate(group(4)):
        public = bench.calibrate(a)
        for i, j in combinations(range(4), 2):
            series = public.series((i, j))
            lag, score, (_, _, p) = model.predict(series)
            goal = forecast([a], i, j).probability
            counts["trials"] += 1
            counts["matches"] += int(abs(p-float(goal)) <= 1e-12)
            counts["always_zero_matches"] += int(goal == 0)
            counts["false_zero"] += int(p == 0 and goal > 0)
            counts["false_positive"] += int(p > 0 and goal == 0)
            if index in (286, 284) and (i, j) == (0, 3):
                example.append(dict(button=index, lag=lag, response=score, forecast=p,
                                    actual=str(goal)))
    return dict(counts), example


def run_blind():
    bench = Bench()
    a, small, one_step, shuffled, seen_a, info_a = train_one(bench, 31401)
    b, _, _, _, seen_b, info_b = train_one(bench, 31402)
    selectors = {"A": a, "B": b}
    controls = {"one_step": one_step, "shuffled": shuffled}
    rng, check_rng = Random(31403), Random(31404)
    primary, shifted = Scores(), Scores()
    by_size, rollouts, returns = {}, Counter(), Counter()
    transcript = sha256()
    for n in (8, 10, 12, 14, 16):
        local = Scores()
        for _ in range(32):
            pair, (i, j, k) = cycle_pair(n, rng)
            models = [bench.calibrate(route) for route in pair]
            panels = [model.series((i, j)) for model in models]
            predictions = [a.predict(s) for s in panels]
            for route, model, (lag, _, _) in zip(pair, models, predictions, strict=True):
                rollouts[lag] += 1
                returns[bench.check(route, model, lag, check_rng)] += 1
            alt = [model.series((i, k)) for model in models]
            targets = [forecast([route], i, j).probability for route in pair]
            changed = [forecast([route], i, k).probability for route in pair]
            for scores in (primary, local):
                scores.score(panels, targets, selectors, controls, small)
            shifted.score(alt, changed, selectors, controls, small)
            transcript.update(json.dumps([pair, i, j, k, predictions, list(map(str, targets)),
                                          list(map(str, changed))], sort_keys=True).encode())
        by_size[n] = local.report()
    mixed, example = breadth(bench, a)
    return dict(training=[info_a, info_b], four_port_anchors=small.anchors,
                training_button_overlap=len(seen_a & seen_b),
                one_step=one_step.describe(), shuffled=shuffled.describe(),
                adjacent=primary.report(), shifted=shifted.report(), by_size=by_size,
                breadth=mixed, menu6=example, checked_programs=dict(rollouts),
                return_types=dict(returns), tape=bench.receipt(),
                test_sha256=transcript.hexdigest())

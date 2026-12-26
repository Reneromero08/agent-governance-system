"""Evaluate the second search separately after the observed failure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from itertools import combinations
from random import Random

import numpy as np

from guard import guarded
from independent import group
from instrument import census, learn, stability, symbol, trajectory
from panels import Bench, cycle_pair, feedback, repeated, require
from predict import forecast


def fit(bench, seed):
    rng, examples = Random(seed), []
    for n, reps in ((4, 24), (6, 8)):
        for _ in range(reps):
            routes, (i, j, _) = cycle_pair(n, rng)
            for action in routes:
                model = bench.calibrate(action)
                examples.append((census(model, (i, j)), feedback(action, (i, j))))
    return learn(examples)


def check_sensor(bench, route, model, pair, table, rng):
    n = len(route)
    x = tuple(rng.choice((-1, 1)) for _ in range(n))
    decoded = trajectory(model, pair, np.array([x]))[0]
    i, j = pair
    for lag in range(2*n+1):
        y = bench.read("history", repeated(route, lag) if lag else (), x)
        actual = (table >> symbol(y[i], y[j])) & 1
        predicted = (table >> int(decoded[lag])) & 1
        require(actual == predicted, "Predicted reading differed from sensor")
    return 2*n+1


def score(tally, route, model, pair, table):
    p = stability(census(model, pair), table)
    truth = forecast([route], *pair).probability
    tally["trials"] += 1
    tally["matches"] += int(p == truth)
    tally["false_zero"] += int(p == 0 and truth > 0)
    tally["false_positive"] += int(p > 0 and truth == 0)
    tally["overestimate"] += int(p > truth)
    tally["underestimate"] += int(p < truth)
    return p, truth


def run_followup():
    bench = Bench()
    winners, errors = fit(bench, 31401)
    other, other_errors = fit(bench, 31402)
    table = winners[0]
    train = dict(winners=winners, recipient_winners=other, error=errors,
                 recipient_error=other_errors, chosen=table)
    old = Random(31403)
    adjacent, shifted = Counter(), Counter()
    for n in (8, 10, 12, 14, 16):
        for _ in range(32):
            routes, (i, j, k) = cycle_pair(n, old)
            for route in routes:
                model = bench.calibrate(route)
                score(adjacent, route, model, (i, j), table)
                score(shifted, route, model, (i, k), table)
    rng, check = Random(31407), Random(31408)
    fresh, steps = Counter(), 0
    for n in (5, 7, 9, 11, 13, 15):
        for _ in range(8):
            routes, (i, _, _) = cycle_pair(n, rng)
            j = i
            for _ in range(rng.randint(2, n-2)):
                j = abs(routes[0][j])-1
            for route in routes:
                model = bench.calibrate(route)
                score(fresh, route, model, (i, j), table)
                steps += check_sensor(bench, route, model, (i, j), table, check)
    all_four, identity = Counter(), None
    guard_tally = Counter(reported=0, errors=0)
    for route in group(4):
        model = bench.calibrate(route)
        for pair in combinations(range(4), 2):
            p, truth = score(all_four, route, model, pair, table)
            answer, reason = guarded(model, pair, table, p)
            guard_tally[reason] += 1
            if answer is not None:
                guard_tally["reported"] += 1
                guard_tally["errors"] += int(answer != truth)
            if route == (1, 2, 3, 4) and pair == (0, 1):
                identity = dict(predicted=str(p), actual=str(truth))
    return dict(training=train, adjacent=dict(adjacent), shifted=dict(shifted),
                odd=dict(fresh), breadth=dict(all_four), identity=identity,
                reporting_guard=dict(guard_tally), sensor_history_steps=steps, tape=bench.receipt())

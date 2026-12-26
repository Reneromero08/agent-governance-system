"""Additional simulated training streams after the initial two disagreed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from random import Random

from worlds import OPTIONS, act, draw, require
from observers import Table, public_keys
from votes import LOW, HIGH, confidence, images, vote
from evaluate import credit, number


def block(rng):
    """Same menus and posterior rewards as train(), using the source-frame proof."""
    for n in (6, 8):
        for k in range(192):
            trial = draw(n, rng, "matching", k)
            y = act(trial.secret, trial.x)
            for key, (i, j) in zip(public_keys(trial.routes, trial.pair), OPTIONS, strict=True):
                orbit = images((trial.routes[i], trial.routes[j]), trial.pair)
                yield key, confidence(vote(orbit, y))


def form(weights):
    """Sum policy-dependent contributions for each pair of visible keys."""
    matrix = defaultdict(Counter)
    totals = Counter()
    fixed = Counter()
    for (a, b), weight in weights.items():
        if a.public > b.public:
            a, b = b, a
        ua, ub = a.utilities(), b.utilities()
        for kind, mass in weight.items():
            fixed[kind] += mass*max(sum(ua), sum(ub))/2
            totals[kind] += mass
            for t, x, y in zip((LOW, HIGH), ua, ub, strict=True):
                for arm in (0, 1, 2):
                    matrix[(a.public, b.public), t, arm][kind] += mass*credit((x, y), arm)/2
    return matrix, totals, fixed


def assess(table, population):
    matrix, totals, fixed = population
    scores = Counter()
    for keys, t, arm in matrix:
        if arm == 0:
            chosen = table.plan(keys, t)
            scores.update(matrix[keys, t, chosen])
    return {kind: (scores[kind]-fixed[kind])/totals[kind] for kind in totals}


def summarize(values):
    return dict(mean_gain=number(sum(values)/len(values)),
                better=sum(x > 0 for x in values), ties=sum(x == 0 for x in values),
                minimum=number(min(values)), maximum=number(max(values)))


def repeat(weights, original, census_averages):
    population = form(weights)
    for idx, base in enumerate(original[:2]):
        table = Table(block(Random(31501+idx)))
        require(table.export() == base.export(), "Simulated and measured feedback differ")
        for kind, delta in assess(table, population).items():
            summary = census_averages[kind]
            actual = summary["independent" if idx else "adaptive"]-summary["fixed_oracle"]
            require(abs(float(delta)-actual) < 1.1e-9, "Population score mismatch")
    gains = defaultdict(list)
    for seed in range(31701, 31765):
        rng = Random(seed)
        rows = []
        for step in range(1, 5):
            rows.extend(block(rng))
            if step in (1, 4):
                for name, delta in assess(Table(rows), population).items():
                    gains[f"{name}_{step}x"].append(delta)
    return dict(seeds=[31701, 31764],
                summary={k: summarize(v) for k, v in gains.items()},
                per_seed={k: list(map(number, v)) for k, v in gains.items()})

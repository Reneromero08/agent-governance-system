"""Learn the value of a question from the following independent spot check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B strategy.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction

CUTS = (25, 50, 75, 80, 90)
UNIT = 65536
MINIMUM = 100
SCALE = 10**9
FIXED = {"target": 0, "p06": 4096, "p12": 8192, "p25": 16384, "p50": 32768,
         "p75": 49152, "uniform": UNIT}


def certainty(weights):
    # Flooring preserves every integer threshold, even at equality.
    return 100*max(weights[:-1])//sum(weights)


def reward(skipped, actual, j, y):
    def loss(p):
        return Fraction(p.numerators[j]-p.denominator*y, p.denominator)**2
    return round(SCALE*(loss(skipped)-loss(actual)))


def route(rule, level):
    return rule["low"] if level < rule["cut"] else rule["high"]


def fit(examples):
    # Input contains only (percentage, audit flag, next-audit reward or None).
    # The last decision of each stream never receives a reward.
    scored = [(p, a, r) for p, a, r in examples if r is not None]
    if not scored:
        raise ValueError("No independent validation")
    candidates, values, bins = [], [], {}
    for threshold in (0, *CUTS):
        cells = [[[0, 0] for _ in range(2)] for _ in range(2)]
        for p, a, r in scored:
            box = cells[int(p >= threshold)][a]
            box[0] += 1
            box[1] += r
        bins[str(threshold)] = cells
        if threshold and min(n for grp in cells for n, _ in grp) < MINIMUM:
            continue
        for low in [0, 1]:
            high = 1-low if threshold else low
            estimate = Fraction(0)
            for grp, action in zip(cells, (low, high), strict=True):
                freq = sum(n for n, _ in grp)
                if freq:
                    count, gain = grp[action]
                    estimate += Fraction(freq*gain, count*len(scored))
            values.append(estimate)
            candidates.append(dict(cut=threshold, low=low, high=high,
                                   value=[estimate.numerator, estimate.denominator]))
    choice = candidates[values.index(max(values))]
    constant = int(values[1] > values[0])
    routed = sum(route(choice, level) for level, _, _ in examples)
    return dict(chosen=choice, constant=constant, rate=round(Fraction(UNIT*routed, len(examples))),
                routed=routed, decisions=len(examples), scored=len(scored), bins=bins,
                candidates=candidates)


def rates(model, level):
    action = route(model["chosen"], level)
    return dict(**FIXED, learned=UNIT*action, reverse=UNIT*(1-action),
                constant=UNIT*model["constant"], rate=model["rate"])

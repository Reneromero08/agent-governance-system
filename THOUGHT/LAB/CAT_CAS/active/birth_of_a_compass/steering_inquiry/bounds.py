"""Count successful site sequences and solve the fair four-question problem exactly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from functools import cache

from bank import visible_pool
from learner import ALL, METHODS, Model, check, choice, row_patterns, target_sets


def initial(past, gap):
    return tuple(bits for bits, need in target_sets(past, gap, 4))


def move(live, gap, failures):
    surviving = tuple(bits & (failures if gap >> j & 1 else ~failures) for j, bits in enumerate(live))
    return bool(surviving[0]), surviving[1:]


def attainable(live, gap, signs):
    """Exact number of winning fixed site sequences in a realized world."""
    @cache
    def count(state):
        if not any(state):
            return 0
        done = 4-len(state)
        total = 0
        for bad in signs[done]:
            hit, after = move(state, gap, bad)
            total += 16**len(after) if hit else count(after)
        return total
    total = count(live)
    count.cache_clear()
    return total


def ideal(live, gap, boards):
    """For independent fair signs, return optimal and uniform success numerators."""
    @cache
    def branch(state):
        if not any(state):
            return 0, 0
        best = uniform = 0
        for col in boards[4-len(state)]:
            chosen = 0
            for bad in (col, ALL ^ col):
                hit, new = move(state, gap, bad)
                if hit:
                    x, y = 2**len(new), 32**len(new)
                else:
                    x, y = branch(new)
                chosen += x
                uniform += y
            best = max(best, chosen)
        return best, uniform
    scores = branch(live)
    branch.cache_clear()
    return scores


def fair_policy(live, gap, boards, k, prefix, trained, method):
    """Average the actual causal policy over all fair local answer strings."""
    patterns = [row_patterns(cols) for cols in boards]

    def branch(state, past, model):
        if not any(state):
            return 0
        i = 4-len(state)
        layers = [(bits, gap >> j & 1) for j, bits in enumerate(state)]
        p = model.forecast(boards[i], patterns[i])
        site, _ = choice(method, boards[i], visible_pool(past, k), layers, p)
        col = boards[i][site]
        value = 0
        for bad in (col, ALL ^ col):
            hit, rest = move(state, gap, bad)
            if hit:
                value += 2**len(rest)
            elif any(rest):
                value += branch(rest, past[1:]+[bad], model.observe(patterns[i], bad))
        return value
    return branch(live, prefix[-10:], trained)


def fair(live, gap, boards, k, prefix, past_patterns, slope):
    model = Model.start(prefix[:12], slope)
    for i, comparison in enumerate(prefix[12:]):
        model = model.observe(past_patterns[i], comparison)
    scores = {method: fair_policy(live, gap, boards, k, prefix, model, method) for method in METHODS}
    optimum, uniform = ideal(live, gap, boards)
    capacity = sum(rows.bit_count() << (3-i) for i, rows in enumerate(live))
    check(max(scores.values()) <= optimum <= min(capacity, 16), "Invalid success bound")
    check(uniform <= optimum*16**4, "Random policy exceeded optimum")
    return dict(optimal=optimum, uniform=uniform, bound=min(capacity, 16), capacity=capacity, scores=scores)

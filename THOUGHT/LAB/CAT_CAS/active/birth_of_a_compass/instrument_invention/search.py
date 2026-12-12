"""Choose programs from anonymous observations alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from itertools import permutations, product


def shape(word):
    """Forget the local button names, retaining just the equality pattern."""
    labels = {}
    return tuple(labels.setdefault(button, len(labels)) for button in word)


def substitute(pattern, first, second):
    if set(pattern) != {0, 1}:
        raise ValueError("A two-slot pattern is required")
    return sum(((first, second)[slot] for slot in pattern), ())


def classify(before, reply):
    returned, rows = reply
    if any(len(row) != 1 for row in rows):
        return "variable" if returned else "damaged_variable"
    joint = set(zip(before, rows, strict=True))
    if len(joint) == len(before):
        return "winner" if returned else "damaged_split"
    return "stable" if returned else "damaged_stable"


def discover(buttons, before, probe):
    """Enumerate through length four even after freezing the first winner."""
    first, patterns, census = None, set(), {}
    for length in range(1, 5):
        counts = Counter()
        for word in product(buttons, repeat=length):
            if any(a == b for a, b in zip(word, word[1:])):
                continue
            kind = classify(before, probe(word))
            counts[kind] += 1
            if kind == "winner":
                if first is None:
                    first = word
                if len(first) == length:
                    patterns.add(shape(word))
        census[length] = dict(counts)
    return first, sorted(patterns), census


def transfer(buttons, before, probe, pattern, budget=24):
    """Extend only returned programs exhibiting variation across repeats."""
    layer = [(b,) for b in buttons]
    first, schedule = None, []
    while layer and len(schedule) < budget:
        frontier = []
        for word in layer[:budget-len(schedule)]:
            kind = classify(before, probe(word))
            schedule.append(len(word))
            if kind == "winner" and first is None:
                first = word
            if kind == "variable":
                frontier.append(word)
        if first is not None or set(pattern) != {0, 1}:
            break
        layer = [substitute(pattern, word, (b,)) for word in frontier for b in buttons]
    return first, schedule


def control(buttons, before, probe, pattern, schedule, rng):
    """Use the same pattern, query lengths and budget, ignoring feedback."""
    first, cursor, depth = None, 0, 1
    while cursor < len(schedule):
        length = schedule[cursor]
        n = schedule[cursor:].count(length)
        options = list(permutations(buttons, depth))
        trials = options if depth == 1 else rng.sample(options, n)
        if len(trials) != n:
            raise ValueError("Unmatched control layer")
        for names in trials:
            word = names[:1]
            for b in names[1:]:
                word = substitute(pattern, word, (b,))
            if len(word) != schedule[cursor]:
                raise ValueError("Unmatched control cost")
            if classify(before, probe(word)) == "winner" and first is None:
                first = word
            cursor += 1
        depth += 1
    return first

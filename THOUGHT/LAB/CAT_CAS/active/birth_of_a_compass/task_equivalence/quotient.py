"""Translate an abstract decision tree to the paid alphabet of each anonymous family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from nine import normalize


def classes(i, pair, hard):
    """Return one class per slot r at a normalized address i+16*r."""
    if i == 15:
        return {0: 15, 2: 46}
    if i in hard:
        return {0: i, 1: i+16, 2: i+31, 3: 47+hard.index(i)}
    # For a cross-pivot pair the two singletons are private. Otherwise
    # one family can single out the merged class and the other a singleton.
    if pair[0] % 2 != pair[1] % 2:
        return {r: i+31 if r in pair else i+16*(r % 2) for r in range(4)}
    side = pair[0] % 2
    return {r: i+16*side if r in pair else i+16*(1-side) if r < 2 else i+31
            for r in range(4)}


def translate(p, code, mapping, hard):
    i, side = p % 16, p//16
    second = (i+31 if not side else 47+hard.index(i)) if i in hard else None

    def bit(slot):
        label = mapping[slot]
        key = 32 if label == p else 64 if label == second else 16
        return int(bool(code & key))

    far = 0 if i == 15 else bit(1-side)
    if i != 15 and far != bit(3-side):
        raise ValueError("Cannot distinguish the opposite pair here")
    raw = (code & 15) | (far << 4) | (bit(side+2) << 5) | (bit(side) << 6)
    if raw in (0, 127):
        raise ValueError("Constant mask")
    return raw


def layout(chart, plan):
    inverse = {token: x for x, token in chart.tokens.items()}
    pairs = {}
    for a, b in plan.shared:
        x, y = inverse[a], inverse[b]
        if x % 16 != y % 16 or x % 16 in pairs or plan.answers[a] != plan.answers[b]:
            raise ValueError("Bad merge")
        pairs[x % 16] = tuple(sorted((x//16, y//16)))
    extra = tuple(i for i in range(15) if i not in pairs)
    if set(plan.additions) != {chart.columns[i] for i in extra}:
        raise ValueError("Wrong inventory")
    return extra, pairs


def compile_nine(trees, chart, plan):
    extra, pairs = layout(chart, plan)
    hard, order = normalize(extra)
    assignments, maps = {}, {}
    for i, actual in enumerate(order):
        mapping = classes(i, pairs.get(actual), hard)
        maps[i] = mapping
        for r, label in mapping.items():
            command = plan.answers[chart.tokens[actual+16*r]]
            if assignments.setdefault(label, command) != command:
                raise ValueError("Incompatible commands")

    def emit(node, visits):
        if isinstance(node, int):
            return assignments[node]
        p, code, lo, hi = node
        raw = translate(p, code, maps[p % 16], hard)
        family = order[p % 16]+16*(p//16)
        q = chart.columns[family]
        mask = sum(1 << z for k, z in enumerate(chart.letters[family]) if raw >> k & 1)
        copy = visits[q]
        visits[q] += 1
        children = emit(lo, visits), emit(hi, visits)
        visits[q] -= 1
        return (q, copy, mask, *children)

    return emit(trees[hard], [0]*31)

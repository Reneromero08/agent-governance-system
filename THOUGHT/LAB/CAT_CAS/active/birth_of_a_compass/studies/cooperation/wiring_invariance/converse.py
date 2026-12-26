"""Test whether robustness alone forces equality on the same calibrated pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256

from game import game
from traces import play, shape, switching
from wire import Answer, bits, insist


def decode(code, stock, depth, charts):
    """Audit the witness directly, including the use of each question."""
    words = iter(code)
    nodes = [0, 0]

    def visit(used, d, possible):
        name = next(words)
        insist(possible and d >= 0, "Unreachable or too long")
        if name >= 128:
            insist(set(possible) == {name-128}, "Invalid answer")
            return Answer(name-128, 1, 0)
        mask = next(words)
        insist(name < 8 and 0 < mask < 31 and used[name] < stock[name], "Invalid query")
        next_used = used.copy()
        next_used[name] += 1
        children = [{}, {}]
        for x, remaining in possible.items():
            allowed = {mask >> chart[x][name] & 1 for chart in charts}
            for b in (0, 1):
                if b in allowed or remaining:
                    children[b][x] = remaining-int(b not in allowed)
        # Both child sets of honest predictions have a label that the
        # other excludes. This rules out adding a purely redundant test.
        responses = [{x for x, amount in child.items() if amount == possible[x]}
                     for child in children]
        a, b = responses
        insist(a-b and b-a, "Unnecessary question")
        nodes[0] += 1
        nodes[1] += bool(a & b)
        return (name, used[name], mask, visit(next_used, d-1, children[0]),
                visit(next_used, d-1, children[1]))

    policy = visit([0]*8, depth, {x: 1 for x in range(16)})
    insist(next(words, None) is None, "Unused program")
    return policy, nodes


def contrast(p, lab, leaves, original):
    # Exploratory case. Use the first ordinary ambiguous endpoint.
    kind = shape(p, 1 | (1 << 9))
    worlds, _ = next((w, d) for w, d in leaves if w.bit_count() == 2 and shape(p, w) == kind)
    charts = [lab.charts[k] for k in bits(worlds)]
    stock, = {original[k][1] for k in bits(worlds)}
    low = tuple(i for i in p.names if stock[i] == 3)
    code, _ = game(p, worlds, low, 10, "switch", witness=True)
    insist(code, "Missing robust policy")
    packet, = lab.rig.store((bytes(code),))
    policy, (tested, variable) = decode(packet, stock, 10, charts)
    faults = [None]+[(i, j) for i, n in enumerate(stock) for j in range(n)]
    changed, paths, worst, first = [], 0, 0, None
    for x in range(16):
        static = [play(policy, chart[x], None)[0] for chart in charts]
        if static[0] != static[1]:
            changed.append(x)
            if not first:
                first = static
        for bad in faults:
            for path, answer in switching(policy, charts, x, bad):
                insist(answer == x, "Changed wiring defeats policy")
                paths += 1
                worst = max(worst, len(path))
    insist(changed and worst == 10, "No counterexample at the same budget")
    return dict(pair=list(bits(worlds)), stock=stock, worst=worst, questions=tested,
                sensitive=variable, vary_clean=changed, first=first, switch_paths=paths,
                sha256=sha256(packet).hexdigest())

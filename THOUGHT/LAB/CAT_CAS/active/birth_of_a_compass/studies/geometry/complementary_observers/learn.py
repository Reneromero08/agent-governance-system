"""Identify signed transitions and synthesize unseen programs from paired measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F


def identify(inputs, outputs):
    """Fit a signed row selector to three paired preparations per port."""
    lookup = {}
    for i, trace in enumerate(zip(*inputs, strict=True), 1):
        lookup[trace] = i
        lookup[tuple(-x for x in trace)] = -i
    if len(lookup) != 8:
        raise ValueError("Preparations leave ambiguous ports")
    route = tuple(lookup[t] for t in zip(*outputs, strict=True))
    if len(route) != 4 or len({abs(i) for i in route}) != 4:
        raise ValueError("Inconsistent signed traces")
    return route


def apply(route, state):
    return tuple(state[i-1] if i > 0 else -state[-i-1] for i in route)


def send(panel):
    """Three shared preparations then three responses per row, one bit per sign."""
    inputs, measurements = panel
    states = [*inputs, *(x for row in measurements for x in row)]
    nibble = [sum((v < 0) << i for i, v in enumerate(x)) for x in states]
    if len(nibble) % 2:
        nibble.append(0)
    return bytes(lo + 16*hi for lo, hi in zip(nibble[::2], nibble[1::2], strict=True))


def receive(payload, inputs, count):
    bits = (count+1)*12
    if len(payload) != (bits+7)//8 or (bits % 8 and payload[-1] >= 16):
        raise ValueError("Invalid message length or padding")
    states = [tuple(-1 if b & (1 << i) else 1 for i in range(4))
              for octet in payload for b in (octet & 15, octet >> 4)]
    align = identify(states[:3], inputs)
    outputs = [apply(align, x) for x in states[3:bits//4]]
    return tuple(identify(inputs, outputs[j:j+3]) for j in range(0, len(outputs), 3))


def local(panel):
    inputs, rows = panel
    return tuple(identify(inputs, row) for row in rows)


def observe(replies, labels):
    """Count agreement within each indistinguishable class of replies."""
    bins = {}
    for r, y in zip(replies, labels, strict=True):
        if r not in bins:
            bins[r] = [0, 0]
        bins[r][y] += 1
    counts = Counter((max(g), sum(g)) for g in bins.values())
    masses = Counter()
    for (yes, n), m in counts.items():
        masses[F(yes, n)] += n*m
    return tuple(sorted((x, F(w, len(labels))) for x, w in masses.items()))


IDENTITY = (1, 2, 3, 4)


def words(actions):
    """Each frame is faithful. Find shortest words by one measured row."""
    seen = {IDENTITY: ""}
    queue = [IDENTITY]
    for x in queue:
        for symbol, data in actions.items():
            y = apply(data[0], x)
            if y not in seen:
                queue.append(y)
                seen[y] = seen[x] + symbol
    return tuple(seen.values())


def predict(actions, labels, programs):
    """No world identifiers, frame law, atlas or test feedback required."""
    table = {"": (IDENTITY,)*len(labels)}
    def evaluate(word):
        if word not in table:
            states = evaluate(word[:-1])
            table[word] = tuple(apply(op, x) for op, x in
                                zip(actions[word[-1]], states, strict=True))
        return table[word]
    return {word: observe(evaluate(word), labels) for word in programs}

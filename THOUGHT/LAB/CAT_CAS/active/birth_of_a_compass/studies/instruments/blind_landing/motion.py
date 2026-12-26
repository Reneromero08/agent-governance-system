"""Generate directed lifts, compare landing names in hypotheses and separate the family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from functools import cache
from itertools import product

import numpy as np

from landing_source import check

# Public indices 0..10 on A and 11..21 on B. The direction of the
# square on A can vary independently of the A-to-B matching.
MAPS = tuple(product((1, -1), range(11)))
CLOCKS = tuple((s, v, d) for s, v in MAPS for d in (1, -1))
ACTIONS = tuple(product(range(3), range(11), range(22)))


def motion(s, v, d):
    forward = tuple(11+(v+s*i) % 11 for i in range(11))
    back = tuple((d+s*(j-v)) % 11 for j in range(11))
    return forward+back


NEXT = tuple(motion(*c) for c in CLOCKS)


def graph_key(step):
    return tuple(sorted(tuple(sorted((i, step[i]))) for i in range(22)))


KEYS = tuple(sorted(set(map(graph_key, NEXT))))
ID = np.asarray([KEYS.index(graph_key(row)) for row in NEXT])
ADJ = np.zeros((22, 11, 11), dtype=np.int64)
for k, g in enumerate(KEYS):
    for a, b in g:
        ADJ[k, a, b-11] = 1


def landing(step, delay, start):
    for _ in range(delay):
        start = step[start]
    return start


@cache
def mask(action):
    delay, start, ref = action
    return tuple(int(landing(row, delay, start) == ref) for row in NEXT)


def available(delays):
    # Equal masks are identical experiments under the uniform word
    # prior. Keep the first representative, including constants.
    choices = {}
    for q in ACTIONS:
        if q[0] in delays:
            choices.setdefault(mask(q), q)
    return tuple(choices.values()), np.asarray(list(choices), dtype=np.int64)


def matching(i, j):
    # Query the pair (+, i), (-, j). Division by 2 uses 6 mod 11.
    q = 1, (6*(j-i)) % 11, 11+(6*(i+j)) % 11
    check(tuple(z for z, v in enumerate(mask(q)[::2]) if v) == (i, 11+j), "Pair")
    return q


DIRECTION = (2, 0, 1)
# Four stars centered on plus and three on minus. Plus 10 is isolated.
FIXED = (DIRECTION,)+tuple(matching(h, 2*h+j) for h in range(4) for j in (0, 1))+tuple(
    matching(4+2*h+j, 8+h) for h in range(3) for j in (0, 1))


def adaptive_path(c):
    # Exact population oracle only. The noisy learner never sees c.
    path = [DIRECTION]
    for j in range(10):
        q = matching(j, j)
        path.append(q)
        if mask(q)[c]:
            path.append(matching(j, (j+1) % 11))
            break
    else:
        path.append(matching(10, 0))
    return path


def partition(actions):
    table = {}
    for c in range(44):
        key = tuple(mask(q)[c] for q in actions)
        table.setdefault(key, []).append(c)
    return list(table.values())

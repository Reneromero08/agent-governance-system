"""Finite coordinate changes and the calibrated reversible sensor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: physical validation of the public response interface
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed permutations
"""
from dataclasses import dataclass
from itertools import combinations, permutations, product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from birth_of_a_distinction.world import Audit, inverse_route

AXES = range(4)
PAIRS = tuple(combinations(AXES, 2))
QUESTIONS = tuple("BCDE"[i] + "BCDE"[j] for i, j in PAIRS)
STATES = tuple(product((1, -1), repeat=4))
GROUP = tuple(tuple(v * s for v, s in zip(p, signs))
              for p in permutations(range(1, 5)) for signs in STATES)
N = len(GROUP)
INDEX = {m: i for i, m in enumerate(GROUP)}
IDENTITY = INDEX[(1, 2, 3, 4)]


def act(m, x):
    return tuple(x[i-1] if i > 0 else -x[-i-1] for i in m)


# Route identifiers are local array indices. Integer composition applies the
# right route first. CONJ[a, m] predicts the second observer's route.
MULT = np.array([[INDEX[act(a, b)] for b in GROUP] for a in GROUP])
INV = np.array([INDEX[inverse_route(a)] for a in GROUP])
IDS = np.arange(N)
CONJ = MULT[INV, MULT]
READINGS = np.array([[act(m, x) for m in GROUP] for x in STATES])
PAIR_VALUES = np.stack([READINGS[:, :, i] * READINGS[:, :, j]
                        for i, j in PAIRS], axis=-1)


def predict(routes):
    """One injective integer for a tuple of route observations."""
    codes = np.zeros(N, dtype=np.int64)
    for a in routes:
        codes = codes * N + CONJ[a]
    return codes


def menu_key(routes):
    # Compare all simultaneous conjugates modulo action order.
    ordered = np.sort(CONJ[list(routes)], axis=0)
    return min(tuple(map(int, col)) for col in ordered.T)


@dataclass(frozen=True)
class Case:
    routes: tuple[int, ...]
    secret: int
    state: int


def draw(rng, seen):
    while True:
        routes = tuple(rng.sample(range(N), 4))
        key = menu_key(routes)
        if key not in seen:
            seen.add(key)
            return Case(routes, rng.randrange(N), rng.randrange(len(STATES)))


def recode(case, h, k, order):
    """Change source by h and recipient by k, then rename the buttons."""
    routes = tuple(int(CONJ[case.routes[i], INV[h]]) for i in order)
    m = int(MULT[h, MULT[case.secret, INV[k]]])
    state = STATES.index(act(GROUP[k], STATES[case.state]))
    # Old question i-j becomes an unsigned pair in the new frame. Flipping
    # exactly one endpoint negates the answer but preserves certifiability.
    old_to_new = [abs(v)-1 for v in GROUP[INV[h]]]
    qmap = [PAIRS.index(tuple(sorted((old_to_new[i], old_to_new[j]))))
            for i, j in PAIRS]
    return Case(routes, m, state), qmap


def swap(slot):
    perm = [1, 2, 3, 4]
    perm[0], perm[slot] = perm[slot], perm[0]
    return tuple(perm)


PROBES = tuple(tuple(-1 if i == j else 1 for j in AXES) for i in AXES)


def sense_port(audit: Audit, route, x, port):
    """One scalar UVu reading after routing, repeated at all dirty phases."""
    perm = swap(port)
    forward = (route, perm, "U", "V", "u")
    backward = (inverse_route(route), perm, "u", "v", "U")
    answers = set()
    for dirty in range(4):
        tape = bytearray([1, *(v % 4 for v in x), dirty])
        answers.add(audit.observe(tape, forward, backward))
    if len(answers) != 1 or not answers <= {-1, 1}:
        raise ValueError("Unstable calibrated reading")
    return answers.pop()


def sense(audit, route, x):
    return tuple(sense_port(audit, route, x, port) for port in AXES)


def measure(audit, route):
    """Decode a full signed route only from its four calibration responses."""
    columns = [sense(audit, route, x) for x in PROBES]
    entries = []
    for row in zip(*columns, strict=True):
        if abs(sum(row)) != 2:
            raise ValueError("Malformed route response")
        sign = sum(row) // 2
        entries.append(sign * (row.index(-sign) + 1))
    return INDEX[tuple(entries)]


def input_reading(audit, case):
    return STATES.index(sense(audit, GROUP[IDENTITY], STATES[case.state]))


def panel(audit, case):
    # Construct the private physical route by composition, independently
    # of the vectorized conjugation table used for hypotheses.
    m = GROUP[case.secret]
    rows = [act(inverse_route(m), act(GROUP[a], m)) for a in case.routes]
    return tuple(measure(audit, row) for row in rows)


def witness_values(case):
    """Evaluator only. Direct multiplication, independent of inferred labels."""
    z = act(GROUP[case.secret], STATES[case.state])
    return tuple(z[i]*z[j] for i, j in PAIRS) + z

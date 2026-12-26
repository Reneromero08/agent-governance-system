"""Public menus, hidden translations and charged reversible measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from dataclasses import dataclass
from itertools import permutations
from math import factorial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "discovery_law"))
sys.path.insert(0, str(LAB))
from independent import act, inverse
from panels import Bench, require

OPTIONS = ((0, 1), (0, 2))
PILOT = ((2, 1, 4, 3, 6, 5), (1, 4, 3, 2, 5, 6), (6, 3, 2, 5, 4, 1))
PAIR = (0, 3)


def frame_count(n):
    return (1 << n)*factorial(n)


def signed(order, rng):
    return tuple(x*rng.choice((-1, 1)) for x in order)


def frame(n, rng):
    return signed(rng.sample(range(1, n+1), n), rng)


def translate(route, m):
    return act(inverse(m), act(route, m))


def recode(routes, pair, h):
    return tuple(translate(r, h) for r in routes), tuple(abs(h[i])-1 for i in pair)


def pilot_shapes():
    shapes = set()
    for h in permutations(range(1, 7)):
        (a, b, c), pair = recode(PILOT, PAIR, h)
        shapes.add((a, tuple(sorted((b, c))), tuple(sorted(pair))))
    return shapes


EXCLUDE = pilot_shapes()


def matching(n, pair, rng, full=False):
    i, j = pair
    k = n//2 if full else rng.randint(1, n//2)
    while True:
        ports = rng.sample(range(n), 2*k)
        out = list(range(1, n+1))
        for u, v in zip(ports[::2], ports[1::2], strict=True):
            out[u], out[v] = out[v], out[u]
        if out[i] != j+1:
            return tuple(out)


def public(n, rng, kind, twists):
    pair = tuple(rng.sample(range(n), 2))
    if kind == "unrestricted":
        while True:
            routes = tuple(frame(n, rng) for _ in range(3))
            if len(set(routes)) == 3:
                return routes, pair
    require(kind == "matching" and n in (6, 8, 10), "Unexpected world")
    while True:
        routes = tuple(matching(n, pair, rng, k == 0) for k in range(3))
        a, b, c = routes
        if len(set(routes)) < 3 or (a, tuple(sorted((b, c))), tuple(sorted(pair))) in EXCLUDE:
            continue
        if twists:
            routes = tuple(signed(r, rng) for r in routes)
        return recode(routes, pair, frame(n, rng))


@dataclass(frozen=True)
class Trial:
    routes: tuple
    pair: tuple
    x: tuple
    secret: tuple


def draw(n, rng, kind, k):
    routes, pair = public(n, rng, kind, k % 2)
    return Trial(routes, pair, signed((1,)*n, rng), frame(n, rng))


def decode(bench, route, category):
    """Return only values inferred from the sensor. Charge even shared trials."""
    n = len(route)
    states = [tuple(-1 if i == j else 1 for i in range(n)) for j in range(n)]
    panel = [bench.read(category, (route,), x) for x in states]
    reply = []
    for col in zip(*panel, strict=True):
        require(abs(sum(col)) == n-2, "Broken calibration")
        sign = sum(col)//(n-2)
        reply.append(sign*(col.index(-sign)+1))
    require(tuple(reply) == route, "Incorrect wire recovery")
    return tuple(reply)


def measure(bench, trial, category):
    return tuple(decode(bench, translate(a, trial.secret), category) for a in trial.routes)

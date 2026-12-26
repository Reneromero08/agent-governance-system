"""Search for a command schedule and preserve every compatible route layout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "checking_the_instrument"))
from prefix import sample
from audit_policy import act
from groups import partitions


LAYOUTS = tuple(partitions(4))
ALL_FACES = (0, 1, 2, 3)
LOCAL = (0, 1, 2)
TASK = (3,)


def word(commands, mask):
    return sum(((mask & c).bit_count() % 2) << t for t, c in enumerate(commands))


def cost(commands, receivers):
    return len(commands)*len(receivers) + sum(x.bit_count() for x in commands)


def distance(commands):
    # Differences of distinct incidence sets give every nonzero mask.
    n = len(commands)
    weights = [word(commands, k).bit_count() for k in range(1, 8)]
    return min(min(weights), n-max(weights))


@lru_cache(maxsize=1)
def search():
    best = None
    census = []
    for n in range(1, 9):
        tried = feasible = 0
        for commands in combinations_with_replacement(range(8), n):
            tried += 1
            if distance(commands) < 3:
                continue
            feasible += 1
            key = cost(commands, TASK), n, commands
            if best is None or key < best:
                best = key
        census.append((n, tried, feasible))
    if best is None:
        raise ValueError("No separating schedule in search class")
    return best[2], tuple(census)


def incident(p, receiver):
    return sum(1 << i for i in LOCAL if p[i] == p[receiver])


@lru_cache(maxsize=2048)
def admissible(commands, trace):
    n = len(commands)
    if not 0 <= trace < 2**n:
        raise ValueError("Trace outside the schedule")
    choices = set()
    for k in range(8):
        d = (trace ^ word(commands, k)).bit_count()
        if min(d, n-d) <= 1:
            choices.add(k)
    return frozenset(choices)


def family(commands, observations):
    possible = {j: admissible(commands, trace) for j, trace in observations.items()}
    return tuple(p for p in LAYOUTS if all(incident(p, i) in s for i, s in possible.items()))


def attachments(layouts):
    return frozenset(incident(p, 3) for p in layouts)


def live(layouts):
    masks = attachments(layouts)
    if len(masks) != 1:
        return None
    return next(iter(masks))


def permitting_redirect(commands, traces):
    # The fourth receiver may follow the task or a copy of any local bank.
    # It still has its own private offset and bounded error.
    visible = family(commands, {i: traces[i] for i in LOCAL})
    senses = admissible(commands, traces[3])
    return tuple(p for p in visible if any(incident(p, i) in senses for i in ALL_FACES))


def route_decision(left, right):
    if not left or not right:
        return None, "invalid"
    if live(left) is None or live(right) is None:
        return None, "unresolved"
    return choose(live(left), live(right))


def first(mask):
    return (mask & -mask).bit_length()-1 if mask else None


def choose(a, b):
    if a is None or b is None:
        return None, "invalid"
    if not a or not b:
        return None, "no_access"
    common = a & b
    return (first(common or a), first(common or b)), "ready"


def plurality(layouts):
    shadows = {p[:3] for p in layouts}
    if len(shadows) != 1:
        return None
    labels = next(iter(shadows))
    return max(LOCAL, key=lambda i: labels.count(labels[i]))


def intervene(roles, traces):
    kind, link, spent, ticks, candidates = sample(roles, lambda i, t: (traces[i] >> t) & 1)
    return kind, link, spent, ticks, len(candidates)


def forecast(audit, fee, votes):
    kind, link, spent, _, _ = audit
    return act(kind, link, fee+spent, votes)

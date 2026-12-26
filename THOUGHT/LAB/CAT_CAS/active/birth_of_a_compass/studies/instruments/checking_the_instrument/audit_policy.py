"""Infer all compatible task partitions from masked responses to two controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "hidden_groups"))
from observer import ALL, LIMIT, N, infer, purchase, select


# Low bits are the earliest ticks. Toggle the first, second or both handles.
SCHEDULE = ((0, 0), (1, 0), (0, 1), (1, 1))*2
COST = N*len(SCHEDULE) + sum(sum(cmd) for cmd in SCHEDULE)
WORDS = tuple(sum((((key & 1)*a) ^ ((key >> 1)*b)) << t
                  for t, (a, b) in enumerate(SCHEDULE)) for key in range(4))


def actuators(roles):
    picks = tuple(i for i, bit in enumerate(roles) if bit)
    if len(roles) != N or len(picks) != 2:
        raise ValueError("Expected four reference and two disputed handles")
    return picks


def fits(trace, key):
    # A private offset can complement an entire response.
    distance = (trace ^ WORDS[key]).bit_count()
    return min(distance, 8-distance) <= 1


@lru_cache(maxsize=15)
def candidate_codes(picks):
    x, y = picks
    return tuple(tuple(int(g == p[x]) + 2*int(g == p[y]) for g in p) for p in ALL)


def surviving(roles, traces):
    if len(traces) != N or any(not 0 <= t < 256 for t in traces):
        raise ValueError("Expected six eight-tick histories")
    allowed = [{k for k in range(4) if fits(t, k)} for t in traces]
    return tuple(p for p, codes in zip(ALL, candidate_codes(actuators(roles)), strict=True)
                 if all(k in valid for k, valid in zip(codes, allowed, strict=True)))


def links(roles):
    return [(i, j) for i, j in product(range(N), repeat=2) if not roles[i] and roles[j]]


def verdict(family, roles):
    if not family:
        return "invalid", None
    if all(select(p, roles) is None for p in family):
        return "no_link", None
    for i, j in links(roles):
        if all(p[i] == p[j] for p in family):
            return "link", (i, j)
    return "unresolved", None


def compare(pair, family, roles):
    """Does every surviving partition support, or every one contradict, this claim?"""
    if not family:
        return "invalid"
    if pair is None:
        votes = {select(p, roles) is None for p in family}
    else:
        i, j = pair
        votes = {p[i] == p[j] for p in family}
    if len(votes) > 1:
        return "unresolved"
    return "supported" if True in votes else "refuted"


def first_refusal(pulses, roles):
    for tick in range(1, 13):
        pair = select(infer(pulses[:, :tick]), roles)
        if pair is None:
            return tick, None
    return 12, pair


def act(kind, pair, paid, votes):
    if not 0 <= paid <= LIMIT:
        raise ValueError("Audit overspent its budget")
    if kind != "link":
        return (None, paid, kind, None)
    if pair is None:
        raise ValueError("Missing comparison")
    answer, cost, reason = purchase(pair, votes, paid)
    if cost > LIMIT:
        raise ValueError("Sampling exceeded joint cap")
    return answer, cost, reason, pair


def policy(roles, pulses, challenge, votes, mode):
    """The budget counts panels consumed here. Full audit does not buy a forecast."""
    if mode == "alone":
        return act(*verdict(surviving(roles, challenge()), roles), COST, votes)
    if mode == "trigger":
        tick, pair = first_refusal(pulses, roles)
        if pair is None:
            return act(*verdict(surviving(roles, challenge()), roles), N*tick+COST, votes)
    pair = select(infer(pulses), roles)
    if mode == "full":
        family = surviving(roles, challenge())
        status, replacement = verdict(family, roles)
        return compare(pair, family, roles), status, replacement, N*12 + COST
    if mode not in ("passive", "trigger"):
        raise ValueError(mode)
    return act("link" if pair is not None else "no_link", pair, N*12, votes)

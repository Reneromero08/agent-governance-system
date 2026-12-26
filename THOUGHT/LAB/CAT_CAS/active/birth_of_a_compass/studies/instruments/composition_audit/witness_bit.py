"""Qualify a small local instrument, then send only a zero-test bit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B peers.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from functools import lru_cache
import json
from typing import NamedTuple

from identities import LEFT, RIGHT, COMPOSED, identity
import align
import votes

SIZE = 64


class Witness(NamedTuple):
    mode: str
    ballots: tuple = ()


def register(ask):
    """Training uses the old preparation. Deployment has no such input."""
    paid = lru_cache(None)(ask)
    j = next((j for j in range(SIZE) if paid(LEFT, (j,))), None)
    if j is None:
        return Witness("dark")
    if paid(LEFT, (j, j)):
        return Witness("zero")
    if paid(LEFT, (j, j, j)):
        return Witness("half")
    old = align.chart(SIZE, paid)
    words = votes.tickets(old.effects, old.root, 33)
    if words is None:
        return Witness("uncertified")
    return Witness("bounded", words)


def encode(witness):
    return json.dumps(witness, separators=(",", ":")).encode("ascii")


def decode(data):
    kind, words = json.loads(data)
    return Witness(kind, tuple(map(tuple, words)))


def direct(ask):
    """Evaluate whether z+c vanishes using current hits on two private inputs."""
    i = next(i for i in range(SIZE) if ask(LEFT, (i,)))
    j = next(j for j in range(SIZE) if ask(RIGHT, (j,)))
    return ask(COMPOSED, (i, j))


def report(witness, ask):
    """Only called on requests for which c is known to be 0 or 32 locally."""
    if witness.mode in ("zero", "half"):
        return direct(ask) ^ int(witness.mode == "half")
    if witness.mode == "bounded":
        t = identity(SIZE, ask)
        votes_for = [0, 0]
        for word in witness.ballots:
            vote = ask(LEFT, (t,)+word)
            votes_for[vote] += 1
            if votes_for[vote] == 17:
                return vote
    raise ValueError("No qualified report")


def question(family, plan, zero):
    """Check the scope of the peer's bit in the learned model before asking."""
    if not family:
        raise ValueError("No family")
    if len({identity_row for _, _, identity_row in family}) == 1:
        return None
    a, b = (rows[2] for rows in family)
    j, = [k for k, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]
    group, = [g for g in plan.groups if g[-1] == j]
    if len(group) != 6 or any(a[k] != zero[k] or b[k] != zero[k] for k in group[:-1]):
        raise ValueError("Outside the two-offset promise")
    return j


def refine(family, zero, j, bit):
    if bit not in (0, 1) or j is None:
        raise ValueError("Missing intervention")
    selected, = [choice for choice in family if (choice[2][j] == zero[j]) == bool(bit)]
    return (selected,)

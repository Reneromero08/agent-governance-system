"""Validate just enough evidence to determine a logical row.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from functools import lru_cache
from typing import NamedTuple

import guard
from guard import learner, REFERENCE, TASK, REPAIR


class Proof(NamedTuple):
    pivotal: int
    observed: int
    lower: int
    verified: bool


def pins(blocks, value, paid):
    """Verify that the feasible single-bit changes determine the entire state."""
    pivots = 0
    for mask, choices in blocks:
        here = mask & value
        if here not in choices:
            raise ValueError("Impossible provisional reply")
        different = [here ^ alt for alt in choices if alt != here]
        needed = 0
        for delta in different:
            if delta.bit_count() == 1:
                needed |= delta
        if needed & ~paid or any(not delta & needed for delta in different):
            raise ValueError("Pivots are not sufficient")
        pivots |= needed
    return pivots


def consequences(model, value, selected):
    """Matching an output proves any input fixed across its full preimage."""
    proved = selected
    for out, i, j, code in reversed(model.gates):
        if not (proved >> out) & 1:
            continue
        cells = [k for k in range(4) if (code >> k) & 1 == (value >> out) & 1]
        if not cells:
            raise ValueError("No preimage")
        for bit, h in ((1, i), (0, j)):
            if all((k >> bit) & 1 == (value >> h) & 1 for k in cells):
                proved |= 1 << h
    return proved & model.kept


def weighted(model, value, pivots, paid):
    """Exact cost on adjacent alternatives. Each pivot alone costs one."""
    hits = [0]*model.size
    for i in learner.indices(pivots):
        delta = guard.expand(model, value ^ (1 << i)) ^ value
        if delta & paid != 1 << i:
            raise ValueError("Invalid paid neighbor")
        for j in learner.indices(delta & ~paid):
            hits[j] |= 1 << i
    # A new measurement costs two. For one or two remaining neighbors
    # buying their paid references separately is at least as good.
    shared = [(j, mask) for j, mask in enumerate(hits) if mask.bit_count() > 2]

    @lru_cache(None)
    def solve(index, missing):
        if index == len(shared):
            return missing.bit_count(), 0, missing
        j, mask = shared[index]
        skip = solve(index+1, missing)
        if (mask & missing).bit_count() <= 2:
            return skip
        cost, new, chosen = solve(index+1, missing & ~mask)
        return min(skip, (cost+2, new+1, chosen | (1 << j)))

    price, _, selected = solve(0, pivots)
    solve.cache_clear()
    proved = consequences(model, value, selected)
    good = proved & pivots == pivots
    return Proof(pivots, selected if good else pivots, price, good)


def compile_proof(model):
    blocks = tuple(guard.partitions(model))

    @lru_cache(256)
    def prove(answer, paid):
        value = sum(bit << i for i, bit in enumerate(answer))
        if guard.expand(model, value) != value or paid & ~model.kept:
            raise ValueError("Invalid task row")
        pivots = pins(blocks, value, paid)
        return weighted(model, value, pivots, paid)

    return prove


class Outcome(NamedTuple):
    prediction: bytes | None
    purchases: tuple
    repairs: tuple
    proof: Proof | None
    checked: tuple
    fallback: bool


def controller(model):
    adaptive = learner.planner(model, "adaptive")
    prove = compile_proof(model)

    def decide(method, ask):
        if method not in ("boundary", "joint", "guard"):
            raise ValueError(method)
        answers, valid, changes = {}, {}, []

        def task(i):
            if i not in answers:
                answers[i] = ask(TASK, i)
            return answers[i]

        def secured(i):
            if i not in valid:
                if not ask(REFERENCE, i):
                    if not ask(REPAIR, i):
                        raise ValueError("Replacement anchor unavailable")
                    changes.append(i)
                    answers.pop(i, None)
                valid[i] = task(i)
            return valid[i]

        provisional = adaptive(secured if method == "guard" else task)
        purchases = tuple(answers)
        proof = None

        def finish(prediction, fallback=False):
            return Outcome(prediction, purchases, tuple(changes), proof, tuple(valid), fallback)

        if method == "guard":
            return finish(provisional)
        if provisional is not None:
            paid = sum(1 << i for i in purchases)
            proof = prove(provisional, paid)
            chosen = proof.pivotal if method == "boundary" else proof.observed
            if all(secured(i) == provisional[i] for i in learner.indices(chosen)):
                return finish(provisional)
        # Old untested values may still be used only after their anchors pass.
        return finish(adaptive(secured), True)

    return decide

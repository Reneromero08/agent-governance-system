"""Certify a provisional answer using only its anonymous measurement program.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"blind_refinement"))
import learner

REFERENCE, TASK, REPAIR = range(3)


def partitions(model):
    """List all allowed bit patterns in each independent component."""
    neighbors = {i: 1 << i for i in learner.indices(model.kept)}
    for i, j in model.related:
        neighbors[i] |= 1 << j
        neighbors[j] |= 1 << i
    remaining = model.kept
    while remaining:
        group = remaining & -remaining
        while True:
            enlarged = group
            for i in learner.indices(group):
                enlarged |= neighbors[i]
            if enlarged == group:
                break
            group = enlarged
        remaining ^= group
        members = list(learner.indices(group))
        choices = []
        for bits in product((0, 1), repeat=len(members)):
            state = sum(bit << i for i, bit in zip(members, bits))
            for i, bit in zip(members, bits):
                affected, ones = model.effects[i][bit]
                if affected & ~group:
                    raise ValueError("Independent components overlap")
                if state & affected != ones:
                    break
            else:
                choices.append(state)
        yield group, tuple(choices)


def expand(model, state):
    value = state & model.kept
    for out, i, j, code in model.gates:
        cell = 2*((value >> i) & 1) + ((value >> j) & 1)
        value |= ((code >> cell) & 1) << out
    return value


def possible(model, blocks, answer, paid):
    """Each pair names one disputed purchase and all differing outputs."""
    value = sum(bit << i for i, bit in enumerate(answer))
    if expand(model, value) != value or paid & ~model.kept:
        raise ValueError("Incomplete or invalid provisional row")
    for mask, choices in blocks:
        current = value & mask
        if current not in choices:
            raise ValueError("Infeasible provisional row")
        for candidate in choices:
            if current == candidate:
                continue
            diff = candidate ^ current
            changed = diff & paid
            if not changed:
                raise ValueError("Purchases did not determine the component")
            if changed.bit_count() == 1:
                yield changed.bit_length()-1, value ^ expand(model, value ^ diff)


class Test(NamedTuple):
    kind: int
    handle: int
    covers: int


def menu(alternatives, paid):
    grouped = {}
    for k, (bad, delta) in enumerate(alternatives):
        for action in [(REFERENCE, bad), *((TASK, i) for i in learner.indices(delta & ~paid))]:
            grouped[action] = grouped.get(action, 0) | (1 << k)
    return tuple(Test(*action, cover) for action, cover in sorted(grouped.items()))


def minimum(choices, count):
    """Exact cover cost with unrestricted overlaps and preference for references."""
    def rank(plan):
        return len(plan), sum(t.kind == TASK for t in plan), plan

    # A check can be discarded when an earlier one covers all its cases.
    useful = []
    for test in sorted(choices):
        if not any(t.covers & test.covers == test.covers for t in useful):
            useful.append(test)
    options = [tuple(t for t in useful if t.covers & (1 << k)) for k in range(count)]
    if not all(options):
        raise ValueError("Uncovered alternative")

    @lru_cache(None)
    def solve(left):
        if not left:
            return ()
        k = min(learner.indices(left), key=lambda i: len(options[i]))
        return min((tuple(sorted((t,)+solve(left & ~t.covers))) for t in options[k]), key=rank)

    result = solve((1 << count)-1)
    solve.cache_clear()
    return result


def compile_guard(model):
    blocks = tuple(partitions(model))

    @lru_cache(256)
    def checks(answer, paid):
        alternatives = tuple(possible(model, blocks, answer, paid))
        return alternatives, minimum(menu(alternatives, paid), len(alternatives))

    return checks


class Decision(NamedTuple):
    prediction: bytes | None
    purchases: tuple
    checks: tuple
    alternatives: int
    repairs: tuple
    fallback: bool


def controller(model):
    plan = learner.planner(model, "adaptive")
    checks = compile_guard(model)

    def decide(method, ask):
        if method not in ("frozen", "guard", "cover"):
            raise ValueError(method)
        known = {}
        verified = set()
        changes = []
        purchases, extra, count = (), (), 0

        def task(i):
            if i not in known:
                known[i] = ask(TASK, i)
            return known[i]

        def verify(i):
            if i in verified:
                return True
            ok = ask(REFERENCE, i)
            if not ok:
                if not ask(REPAIR, i):
                    raise ValueError("Anchor recovery failed")
                known.pop(i, None)
                changes.append(i)
            verified.add(i)
            return ok

        def protected(i):
            verify(i)
            return task(i)

        def finish(prediction, fallback=False):
            return Decision(prediction, purchases, extra, count, tuple(changes), fallback)

        answer = plan(protected if method == "guard" else task)
        purchases = tuple(known)
        if method != "cover":
            return finish(answer)
        if answer is None:
            return finish(plan(protected), True)
        alternatives, extra = checks(answer, sum(1 << i for i in purchases))
        count = len(alternatives)
        for test in extra:
            i = test.handle
            if test.kind == REFERENCE:
                if verify(i):
                    continue
            else:
                if task(i) == answer[i]:
                    continue
                # Either this check changed, or one of the purchases
                # capable of changing this check was wrong.
                if verify(i):
                    for k in learner.indices(test.covers):
                        if not verify(alternatives[k][0]):
                            break
            if changes:
                return finish(plan(task))
            return finish(plan(protected), True)
        return finish(answer)

    return decide

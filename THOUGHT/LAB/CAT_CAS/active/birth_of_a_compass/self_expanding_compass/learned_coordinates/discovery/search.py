"""Apply the learned restriction only to unresolved families, with explicit abstention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from collections import Counter, deque
from random import Random

from common import WIDTH, check, ident
from views import BUDGET, Exhausted, Survey, bits, rotations


def result(s, outputs, history, complete, rounds):
    family = sorted(outputs, key=lambda m: (m.bit_count(), m))
    words = [list(bits(m)) for m in family if m.bit_count() <= WIDTH]
    status = "witness" if words else ("absent" if complete else "unknown")
    return dict(family=family, words=words, status=status, complete=complete,
                levels={str(k): n for k, n in sorted(rounds.items())},
                ranks=len(s.ranks), queries=len(s.memo), trace=ident(history))


def explore(response, pattern, limit=None, budget=BUDGET):
    s = Survey(response, budget)
    orbit = rotations(pattern)
    todo = deque([(s.full, 0)])
    outputs, visited = set(), set()
    history, rounds = [], Counter()
    complete = True
    try:
        while todo:
            mask, depth = todo.popleft()
            u, d = s.view(mask)
            history.append([mask, u, d, depth])
            if not d or u in visited:
                continue
            visited.add(u)
            if d == 1:
                check(s.stable(u), "Invalid singleton support")
                outputs.add(u)
                continue
            if limit is not None and depth >= limit:
                complete = False
                continue
            rounds[depth] += 1
            # The actor sees all rotations of its neural output. The coverage
            # check can veto a claim but cannot add a missing intervention.
            children = sorted({u & m for m in orbit} - {u})
            if {u ^ (1 << i) for i in bits(u)} != set(children):
                complete = False
            todo.extend((child, depth+1) for child in children)
    except Exhausted:
        complete = False
    return result(s, outputs, history, complete, rounds)


def random_views(response, budget, seed):
    # Give the uninformed arm the same distinct rank bill. Sample fresh
    # restrictions of all active positions, independent of the learned orbit.
    rng = Random(6129000+seed)
    s = Survey(response, budget)
    out, history = set(), []
    try:
        u, d = s.view(s.full)
        if d == 1:
            out.add(u)
        else:
            remaining = min(1 << u.bit_count(), budget*2+1)
            keys = rng.sample(range(1 << u.bit_count()), remaining)
            positions = list(bits(u))
            for key in keys:
                mask = sum(1 << positions[i] for i in bits(key))
                v, dim = s.view(mask)
                history.append([mask, v, dim])
                if dim == 1:
                    check(s.stable(v), "Invalid random witness")
                    out.add(v)
                if len(s.ranks) >= budget:
                    break
    except Exhausted:
        pass
    return result(s, out, history, False, Counter())

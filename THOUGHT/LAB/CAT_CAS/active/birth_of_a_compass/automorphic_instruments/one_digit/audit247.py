"""Verify the learned diagnoses, recompute minimax depths and test shuffled panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json

from blind247 import discover
from bound235 import pins
from grade247 import assess, loaded, truth_table
from learn247 import LEARN, WORLDS, sample, simulate, sockets
from peel227 import encoded, mode, need, save
from train245 import shuffle

AUDIT = "audit247.json"
ROUNDS = 32


def targets(row):
    wins = [s for s, v in enumerate(row) if v]
    if not wins:
        return {None}
    size = min(k.bit_count() for k in wins)
    return {k for k in wins if k.bit_count() == size}


@lru_cache(None)
def minimax(rows):
    """Best worst-case reply count over the empirical profiles, allowing ties."""
    if set.intersection(*(targets(r) for r in rows)):
        return 0
    cuts = {tuple(r for r in rows if r[m] == rows[0][m]) for m in range(1, 16)}
    cuts.discard(rows)
    return 1 + min(max(minimax(part), minimax(tuple(r for r in rows if r not in part)))
                   for part in cuts)


def verify(world, truth, layout, result):
    pos = sockets(layout)
    rows = tuple(sorted(set(truth_table(world, i, r) for i, r in enumerate(truth) if not r[0])))
    columns = [set(i for i, r in enumerate(rows) if r[s]) for s in range(16)]
    influential = sorted(pos[k] for k in range(4) if any(
        columns[s] != columns[s ^ (1 << k)] for s in range(16)))
    crossed = any(a-b and b-a for a, b in combinations(columns, 2))
    violated = any(columns[s] - columns[s | b] for s in range(16) for b in (1, 2, 4, 8))
    paths = [assess(result["tree"], pos, row) for row in rows]
    deepest = max(cost for _, cost, _ in paths)
    return dict(profiles=len(rows), exact_support=influential == result["actions"],
                actual_reversal=violated, actual_crossing=crossed,
                reversal_correct=(result["reversal"] is not None) == violated,
                crossing_correct=(result["crossing"] is not None) == crossed,
                no_training_errors=all(k in ("optimal", "unavailable") for k, _, _ in paths),
                depth=deepest, best_depth=minimax(rows), optimal_depth=deepest == minimax(rows))


def audit():
    calibration = loaded()
    truth, layout, _, _ = sample()
    worlds = {}
    for world in WORLDS:
        primary = calibration["worlds"][world]
        # JSON serializes integer pivot keys as strings. Use the same transport
        # as the saved record and compare every field including the trace hash.
        replay = json.loads(encoded(simulate(world, truth, layout, discover)))
        need(replay == primary, "Reader trace did not replay")
        summary = verify(world, truth, layout, primary)
        passes = Counter()
        costs = []
        for i in range(ROUNDS):
            order = shuffle(range(len(truth)), "247/order/%d" % i)
            shuffled = [truth[j] for j in order]
            new_layout = shuffle(layout, "247/layout/%d" % i)
            record = simulate(world, shuffled, new_layout, discover)
            check = verify(world, shuffled, new_layout, record)
            for k in ("exact_support", "reversal_correct", "crossing_correct",
                      "no_training_errors", "optimal_depth"):
                passes[k] += int(check[k])
            costs.append(record["questions"])
        worlds[world] = dict(primary=summary, rounds=ROUNDS, passes=dict(passes),
                             questions=[min(costs), max(costs)])
        print(world, worlds[world], flush=True)
    return dict(worlds=worlds, inputs=pins(LEARN, "grade247.py", "audit247.py"))


if __name__ == "__main__":
    write = mode()
    save(AUDIT, encoded(audit()), write)

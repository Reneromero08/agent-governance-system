"""Compile sample-producing experiments from anonymous response tables.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import product
from math import fsum, log
import numpy as np

START = (64, 192)
LIMIT = 8
ARMS = ('live', 'static', 'immediate', 'collision', 'entropy')


def distributions(table, ids, stock, meter):
    # Pair order is numeric, independent of the presentation of hypotheses.
    levels = np.array(sorted(stock), dtype=int)
    keys = (256*levels[:, None]+levels).ravel()
    values = table[ids[:, None], keys]
    meter['cells'] += values.size
    counts = np.bincount((values+256*np.arange(len(keys))).ravel(),
                         minlength=256*len(keys)).reshape(-1, 256)
    unsolved = len(ids)-(counts == 1).sum(axis=1)
    collision = (counts*counts).sum(axis=1)
    return keys, values, counts, unsolved, collision


def next_loss(table, ids, stock, meter):
    if len(ids) == 1:
        return 0, 1
    # Repeating a constant action has exactly the padded loss. Consequently
    # including it in this one-deadline forecast cannot improve the result.
    *_, losses, costs = distributions(table, ids, stock, meter)
    loss = losses.min()
    return int(loss), int(costs[losses == loss].min())


def choose(table, ids, stock, arm, remaining, meter):
    keys, values, counts, losses, costs = distributions(table, ids, stock, meter)
    best = None
    for pos, key in enumerate(keys):
        mass = counts[pos]
        replies = np.flatnonzero(mass)
        if len(replies) == 1 and replies[0] in stock:
            continue
        loss, cost = int(losses[pos]), int(costs[pos])
        if arm in ('live', 'static') and remaining > 1:
            future_loss, future_cost = 0, 0
            for reply in replies:
                child = ids[values[:, pos] == reply]
                future = stock | {int(reply)} if arm == 'live' else stock
                u, v = next_loss(table, child, future, meter)
                future_loss += u
                future_cost += v
            rank = (loss+future_loss, future_cost, cost)
        elif arm == 'collision':
            rank = (cost,)
        elif arm == 'entropy':
            rank = (round(fsum(int(n)*log(n) for n in mass[replies]), 8), cost)
        else:
            rank = (loss, cost)
        if best is None or rank < best[0]:
            best = rank, int(key), values[:, pos], replies
    return best


def compile_tree(table, arm):
    """One decision per public history. No instance ID enters choose()."""
    meter = dict(nodes=0, cells=0)
    paths = [None]*len(table)

    def visit(ids, stock, past):
        choice = None
        if len(ids) > 1 and len(past) < LIMIT:
            meter['nodes'] += 1
            choice = choose(table, ids, stock, arm, LIMIT-len(past), meter)
        if choice is None:
            for i in ids:
                paths[i] = past
            return
        _, key, predicted, outcomes = choice
        for reply in outcomes:
            step = [key//256, key%256, int(reply)]
            visit(ids[predicted == reply], stock | {int(reply)}, past+[step])

    visit(np.arange(len(table)), set(START), [])
    return dict(paths=paths, meter=meter)

"""Synthesize rival rules and choose diagnostic edits on a resettable instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
from itertools import product
import numpy as np
from relay_rivals import ARMS, check, ident
from edits import buckets, quality, statistics


def grammar():
    keys = np.arange(144)
    gap = keys//16
    move = (1+(keys//2)%8)*(1-2*(keys%2))
    legal = (gap > 0) | (move > 0)
    masks = {}
    for a, b, c, op in product(range(-2, 3), range(-2, 3), range(-2, 3), ("=", "<=")):
        z = a*gap+b*move
        row = ((z == c if op == "=" else z <= c) & legal).astype(np.int32)
        masks.setdefault(tuple(row.tolist()), [a, b, c, op])
    atoms = np.array(list(masks), np.int32)
    return atoms, list(masks.values())


def fit(samples):
    counts = np.zeros((len(samples), 144), dtype=np.int32)
    for j, sample in enumerate(samples):
        for i, value in sample[:-1]:
            counts[j, i] = value
    y = np.array([s[-1] for s in samples], dtype=np.int32)
    rules, names = grammar()
    scores = counts @ rules.T
    options = {}
    for i, column in enumerate(scores.T):
        options.setdefault(column.tobytes(), []).append(i)
    keep = {}
    for i, column in enumerate(scores.T):
        for j in options.get((column-y).tobytes(), []):
            v = (rules[i]-rules[j]).tolist()
            keep.setdefault(tuple(v), [names[i], names[j]])
    check(keep, "Language exhausted")
    return dict(formulas=list(keep.values()), votes=[list(z) for z in keep],
                evidence=ident(samples), masks=len(names), candidates=len(names)**2)


def eliminate(prior, predictions, observed):
    return [i for i in prior if predictions[i] == observed]


def release(survivors):
    return survivors[0] if len(survivors) == 1 else None


def choose(arm, predicted, live, inherited):
    if arm == "passive":
        return 0
    if arm == "inherited":
        return int(np.argmax(inherited))
    check(arm == "active", "Unknown selector")
    def cost(row):
        freq = np.unique(row[live], return_counts=True)[1]
        return int(freq @ freq)
    return min(range(len(predicted)), key=lambda i: cost(predicted[i]))


def experiment(world, votes, parent):
    f = world.start
    raw = f @ world.law.T
    signed = np.vstack((world.law, -world.law, np.zeros((1, 256), dtype=np.int32)))
    base = quality(raw)[1]
    groups = buckets(raw)
    outcome = {}
    for arm in ARMS:
        live, trace = list(range(len(votes))), []
        for row in world.moves[:4]:
            if len(live) <= 1:
                break
            counts, work = statistics(groups, signed, f, row)
            predictions = counts @ votes.T
            j = choose(arm, predictions, live, counts @ parent)
            flip = int(row[j])
            a, b = divmod(flip, 256)
            trial = raw.copy()
            trial[a] -= 2*f[a, b]*world.law[:, b]
            response = quality(trial)[1]-base
            predicted = predictions[j].tolist()
            live = eliminate(live, predicted, response)
            trace.append(dict(choice=j, edit=flip, predicted=predicted,
                              effect=response, live=live, pairs=int(work)))
        release_set = trace[1]["live"] if len(trace) >= 2 else live
        outcome[arm] = dict(steps=trace, released=release(release_set))
    return dict(installation=world.fingerprint(), arms=outcome)

"""Build common panels and score each decision after its private observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from pathlib import Path
import sys

import numpy as np

from stopping import BUDGETS, LIMIT, Decision, fixed, sequential

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "active_inquiry"))
from experiment import build, controller, judge, panel, plan, require, split


CHANNELS = ("clean", "shuffle", "weak", "inverted")
POLICIES = ("sequential", "unique", *(f"{policy}_{n}" for n in BUDGETS
                                   for policy in ("forced", "test")))
EMPTY = Decision(None, 0, "setup")


def monitor(models, offer):
    """Return the observable coordinate and vote orientation. No world argument."""
    if len(models) != 2:
        return None
    coord = int(np.argmax(np.abs(models[0].head[0]-models[0].head[1])))
    signs = np.stack([np.sign(m.head[m.read(offer), coord]) for m in models])
    if not signs[0, 0] or not np.array_equal(signs[0], -signs[1]) or signs[0].sum() != 0:
        return None
    return coord, int(signs[0, 0])


def channels(y, seed):
    # One permutation for the entire feed. Prefixes never change with the budget.
    order = np.random.default_rng(seed+70).permutation(len(y))
    flips = np.random.default_rng(seed+71).random(len(y)) < .30
    return dict(clean=y, shuffle=y[order], weak=y*np.where(flips[:, None], -1, 1),
                inverted=y[np.arange(len(y)) ^ 1])


def read_votes(targets, coordinate, first):
    for i, y in enumerate(targets):
        yield int(y[coordinate] == (first if i % 2 == 0 else -first))


def first_unique(training, raw, y):
    for n in range(2, LIMIT+1, 2):
        models = training.add(raw[:n], y[:n]).winners()
        if len(models) == 1:
            return Decision(0, n, "answer"), models
    return Decision(None, LIMIT, "cap"), ()


def simulate(seed):
    w = build(seed)
    train, offers, test, useful = split(w)
    training, previews, details = plan(w, train, offers)
    models, choice = training.winners(), details["request"]
    spec = None if choice is None else monitor(models, previews[choice])
    row = dict(seed=seed, choice=choice, useful=useful, axis=None, aligned=False, channels={})
    if spec is None:
        return row, w.receipt
    axis, first = spec
    raw, y = panel(w, offers[choice], choice)
    require(len(y) == LIMIT, "Panel length")
    frozen = {}
    for name, target in channels(y, seed).items():
        decision = sequential(read_votes(target, axis, first))
        unique, fitted = first_unique(training, raw, target)
        # Record the entire panel for fixed comparators only after stopping.
        votes = tuple(read_votes(target, axis, first))
        frozen[name] = (decision, unique, fitted, votes)

    policy = controller(w)

    def score(group):
        s = judge(w, group, test, previews, policy)
        return [s["recovered"], s["transfer"], s["loss"]]

    scores = [score((m,)) for m in models]
    # Verify the assumptions of the clean path calculation independently.
    correct = [i for i, s in enumerate(scores) if s[0]]
    truth = int(w.latent[offers[choice, 0], 0] * w.polarity[axis])
    aligned = len(correct) == 1 and w.perm[axis] == 0 and first*(-1)**correct[0] == truth
    row.update(axis=axis, first=first, aligned=bool(aligned), scores=scores)
    for name, (decision, unique, fitted, votes) in frozen.items():
        raw_bits = sum(int(b) << i for i, b in enumerate(votes))
        row["channels"][name] = [f"{raw_bits:032x}", list(decision), list(unique),
                                 score(fitted) if fitted else None]
    return row, w.receipt


def outcomes(row, channel):
    if not row["channels"]:
        return {method: (EMPTY, None) for method in POLICIES}

    def result(decision):
        return decision, (row["scores"][decision.answer] if decision.answer is not None else None)

    packed, stop, unique, fit = row["channels"][channel]
    votes = [(int(packed, 16) >> i) & 1 for i in range(LIMIT)]
    records = dict(sequential=result(Decision(*stop)), unique=(Decision(*unique), fit))
    for n in BUDGETS:
        records[f"forced_{n}"] = result(fixed(votes, n, False))
        records[f"test_{n}"] = result(fixed(votes, n, True))
    return records

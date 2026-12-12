"""Select reference pairs from anonymous taps and correct a decision using a shared budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "when_to_stop"))
from stopping import LIMIT, sequential


ROLES = "FDQ"
ROUTES = dict(unchecked="Q", familiar="FQ", new="DQ", diagnose="FDQ", guard="FDQ")


class Outcome(NamedTuple):
    answer: int | None
    estimates: tuple
    cost: tuple
    reason: str


def reference(models, axis, preview):
    """Return the predicted orientation only if both forecasts agree at both ends."""
    predictions = np.stack([np.sign(m.head[m.read(preview), axis]) for m in models])
    if not np.array_equal(predictions[0], predictions[1]):
        return None
    first, second = predictions[0]
    return int(first) if first and first == -second else None


def select(models, axis, familiar, other):
    """Candidates are anonymized sensor pairs. No feedback or start identity."""
    if len(models) != 2:
        return None
    d = reference(models, axis, other)
    if d is None:
        return None
    for i, preview in enumerate(familiar):
        f = reference(models, axis, preview)
        if f is not None:
            return i, f, d
    return None


def decide(rule, streams, limit=LIMIT):
    """Keep stage boundaries fixed. Only the remaining budget passes to the next stage."""
    answers = [None]*3
    spent = [0]*3

    def finish(reason, answer=None):
        return Outcome(answer, tuple(answers), tuple(spent), reason)

    for role in ROUTES[rule]:
        left = limit - sum(spent)
        if not left:
            return finish("cap")
        i = ROLES.index(role)
        stage = sequential(streams[role], left)
        spent[i] = stage.spent
        answers[i] = stage.answer
        if stage.answer is None:
            return finish(stage.reason)
        if rule == "guard" and role == "D" and answers[0] != answers[1]:
            return finish("conflict")
    f, d, q = answers
    correction = 0 if rule == "unchecked" else (f if rule == "familiar" else d)
    return finish("answer", q ^ correction)

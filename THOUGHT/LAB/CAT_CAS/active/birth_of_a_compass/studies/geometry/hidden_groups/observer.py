"""Infer compatible groupings and choose a calibration pair without physical identities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "self_calibration"))
from calibration import LIMIT, decide
from groups import partitions


N = 6
ALL = tuple(partitions(N))


def canonical(labels):
    """Only equality is meaningful. Canonicalize by order of first appearance."""
    seen = {}
    return tuple(seen.setdefault(x, len(seen)) for x in labels)


def classify(models, previews):
    if len(models) != 2:
        return None
    axis = int(np.argmax(np.abs(models[0].head[0] - models[0].head[1])))
    signs = np.stack([np.sign(m.head[m.read(previews), axis]) for m in models])
    if (signs == 0).any() or np.any(signs[:, :, 0] != -signs[:, :, 1]):
        return None
    role = tuple(int(x) for x in (signs[0, :, 0] != signs[1, :, 0]))
    return axis, role, signs[0, :, 0].astype(int)


def infer(pulses):
    """Compare changes, removing every unknown constant offset."""
    rows = np.asarray(pulses, dtype=np.uint8)
    if rows.ndim != 2 or len(rows) != N:
        raise ValueError("Need one pulse history per handle")
    normalized = rows ^ rows[:, :1]
    return canonical(tuple(row) for row in normalized.tolist())


def refines(fine, coarse):
    return all(fine[i] != fine[j] or coarse[i] == coarse[j]
               for i in range(N) for j in range(i))


@lru_cache(maxsize=None)
def compatible(coarse):
    return tuple(p for p in ALL if refines(p, coarse))


def select(groups, roles):
    for i in range(N):
        if roles[i]:
            continue
        for j in range(N):
            if roles[j] and groups[i] == groups[j]:
                return i, j
    return None


def purchase(link, votes, paid):
    if link is None:
        return None, paid, "no_link"
    a, q = link
    # Reuse the old two-stage calibration. The reader supplies one vote
    # at a time only for the two selected handles.
    trial = decide("new", {"D": iter(votes[a]), "Q": iter(votes[q])}, LIMIT-paid)
    return trial.answer, paid + sum(trial.cost), trial.reason

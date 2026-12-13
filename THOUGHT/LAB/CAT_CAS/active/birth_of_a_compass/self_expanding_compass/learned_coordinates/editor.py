"""Choose a reversible column addition or stop using a second NativeEigenCore.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from functools import lru_cache
from itertools import combinations
from random import Random

from labio import STUDENT
from geometry import envelope, import_policy, open_record, transition
from ledger import check, span
from pointer import Pointer, scores

import torch

LIMIT = 16
KIND = "compass.reversible_column_policy.v1"
SEED = 6220310


def initial():
    torch.manual_seed(SEED)
    return Pointer().eval()


def freeze(model):
    w = model.export()
    return envelope(KIND, w, [transition({}, w, "selection_by_draft_rank", 0)],
                    "choose a target and donors, or stop")


def reload(raw, key):
    model = Pointer.load(open_record(raw, key, KIND))
    check(freeze(model) == raw, "Unbound editor data")
    return model


def student(raw):
    return scores(import_policy(raw, STUDENT))


def columns(values, count):
    return tuple(sum(((v >> j) & 1) << i for i, v in enumerate(values)) for j in range(count))


def apply(cols, action):
    t, *donors = action
    check(len(action) in (2, 3) and len(set(action)) == len(action) and
          all(type(j) is int and 0 <= j < len(cols) for j in action), "Invalid addition")
    out = list(cols)
    for j in donors:
        out[t] ^= cols[j]
    return tuple(out)


def transform(obs, trace):
    check(len(trace) <= LIMIT, "Overlong transformation")
    old = columns(obs["response"], obs["lines"])
    now = old
    for action in trace:
        now = apply(now, action)
    check(span(old) == span(now) == span(old+now), "Program kernel changed")
    image = list(columns(now, len(obs["response"])))
    for action in reversed(trace):
        now = apply(now, action)
    check(now == old, "Failed inversion")
    return dict(obs, response=image)


@lru_cache(maxsize=18)
def menu(d):
    return tuple((t, *s) for t in range(d) for n in (1, 2)
                 for s in combinations([i for i in range(d) if i != t], n))


def choose(table, obs):
    # Cache the four neural outputs at nanounit resolution. A possible edit
    # is scored on (old target bit, donor parity) at each button. No sign
    # preference or desired Hamming weight is built into the coefficients.
    c00, c01, c10, c11 = (round(v*10**9) for v in table)
    size = len(obs["response"])
    base = c00*size
    a, b, c = c10-c00, c01-c00, c11-c10-c01+c00
    moves = menu(obs["lines"])
    cols = columns(obs["response"], obs["lines"])
    seen = {cols}
    trace, inspected, reason = [], 0, "budget"
    for _ in range(LIMIT):
        champion, action = 0, None
        inspected += len(moves)
        bias = [base+a*x.bit_count() for x in cols]
        for step in moves:
            t = step[0]
            donor = cols[step[1]]
            if len(step) == 3:
                donor ^= cols[step[2]]
            value = bias[t]+b*donor.bit_count()+c*(donor & cols[t]).bit_count()
            if value > champion:
                champion, action = value, step
        if action is None:
            reason = "stop"
            break
        proposed = apply(cols, action)
        if proposed in seen:
            reason = "cycle guard"
            break
        cols = proposed
        seen.add(cols)
        trace.append(list(action))
    edited = dict(obs, response=list(columns(cols, size)))
    check(edited == transform(obs, trace), "Returned frame disagrees with its trace")
    return edited, dict(trace=trace, inspected=inspected, reason=reason)


def conjugate(trace, d, index):
    order = list(range(d))
    Random(4120320+index).shuffle(order)
    return [[order[k] for k in a] for a in trace]

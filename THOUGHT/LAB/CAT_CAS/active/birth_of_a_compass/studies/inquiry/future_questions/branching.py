"""Prepare replayable states and follow single-answer branches without evaluator labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

HOME = Path(__file__).resolve().parent
PREV = HOME.parent / "commitment_distance"
sys.path.insert(0, str(PREV))
from paths import (ALL, DEN, EMPTY, SCALE, TEST, TRAIN, State, Store, advance, columns,
                   encode, frozen_policy, journal, library, plan, require, seal, source_hashes)
from questions import WINDOW


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME / name).read_bytes())


def rounded(a, b):
    return (2*a+b)//(2*b)


def features(support, n, contrary, disagreement):
    """Integers in units of 1/256. Match fractions refer to the rival set only."""
    f = max(n, 1)
    return [rounded(256*support, f), rounded(1024*support*(f-support), f*f),
            rounded(256*contrary, DEN), rounded(1024*contrary*(DEN-contrary), DEN*DEN),
            256*disagreement]


def menu(rules, ref, draft, q, rivals):
    n, rows = rivals.bit_count(), []
    for j in range(16):
        sign = draft.word >> j & 1
        col = rules.positive[j]
        match = sum(rivals >> k & 1 for k in col)
        match = match if sign else n-match
        p = draft.parent[j]
        rows.append(features(match, n, DEN-p if sign else p, sign ^ (rules.words[ref] >> j & 1)))
    return dict(q=q, challenge=draft.test, split=draft.split, n=n, x=rows)


def levels(thresholds):
    return sorted({t-d for t in thresholds for d in (1, 2, 3)})


def histories(public, thresholds, pay, table, commitment):
    """Only the current public word, q and earlier purchases enter a plan.

    pay(i, arm, j) returns one bit. Its arm argument selects an evaluator
    stream, and never enters the reader's planning or state update.
    """
    cache = {}

    def frame(i):
        x, q = public[i]
        require(type(x) is int and 0 <= x < 1 << 48 and type(q) is int and q in range(16),
                "Public frame")
        if i not in cache:
            cache[i] = library.Rules(x)
        return cache[i], x, q

    warm = library.BASE
    for i in range(16):
        rules, _, q = frame(i)
        warm = rules.update(warm, q, pay(i, -1, q))
    ref = library.reference(warm)
    state = State(library.initialize("partial", warm), EMPTY, Store(), ())
    for i in range(16, 82):
        rules, x, q = frame(i)
        work = plan(state, rules, x, q, ref)
        if i >= 56 and work[0].run == 0 and len(state.evidence) == WINDOW:
            break
        state = advance(state, work, rules, x, ref, q, pay(i, -1, q), table)
    else:
        return None
    start, h = i, state.slot.rule
    checkpoints = {}
    for r in range(max(levels(thresholds))+1):
        i = start+r
        rules, x, q = frame(i)
        work = plan(state, rules, x, q, ref)
        draft = work[0]
        # A wrong archive at preparation is screened out by the evaluator.
        if draft.run != r:
            return dict(start=start, h=h, invalid=True)
        if r in levels(thresholds):
            rivals = ALL ^ (1 << h)
            for mask in state.evidence:
                rivals &= mask
            choice = menu(rules, ref, draft, q, rivals)
            trajectories = []
            for first in range(16):
                arms = []
                for arm in range(4):
                    branch, records = state, []
                    for age in range(7):
                        board, word, tie = frame(i+age)
                        proposed = work if not age else plan(branch, board, word, tie, ref)
                        forecast = proposed[0]
                        j = first if not age else forecast.split
                        bit = pay(i+age, arm, j)
                        records.append((forecast.run, forecast.parent, forecast.word, j, bit))
                        if age < 6:
                            branch = advance(branch, proposed, board, word, ref, j, bit, table)
                    commitment.update(journal(records))
                    arms.append(records)
                trajectories.append(arms)
            checkpoints[r] = (choice, rivals, trajectories)
        if r < max(levels(thresholds)):
            state = advance(state, work, rules, x, ref, q, pay(i, -2, q), table)
    return dict(start=start, h=h, ref=ref, points=checkpoints)


def paid_only(entry, thresholds, table, commitment):
    """Replay only from the public panels and recorded purchases. Detect site or order drift."""
    keys = iter(bytes.fromhex(entry["paid"]))

    def pay(i, arm, j):
        code = next(keys, 255)
        require(code < 32 and code % 16 == j, "Inconsistent payment")
        return code >> 4

    trace = histories(entry["public"], thresholds, pay, table, commitment)
    require(next(keys, None) is None, "Extra payment")
    return trace

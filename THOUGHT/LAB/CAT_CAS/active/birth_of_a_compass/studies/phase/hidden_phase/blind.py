"""Infer a clock from an ordered prefix and commit forecasts before paid replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from hashlib import sha256

import numpy as np

from untagged import (BLOCK, CAP, LIMIT, N, READINGS, TRAIN, check, digest)
from wagers import THRESHOLD, neighborhoods, weights
from reserve import Track


def fit(prefix):
    # No clock, task, current offer, game state or hidden dictionary.
    # Dynamic programming over positions eliminates enumeration of 2^p
    # programs. The search retains all translation scores until argmax.
    check(len(prefix) == TRAIN, "Training length")
    _, _, hits = neighborhoods()
    columns = [hits[u, v] for u, v in prefix]
    top = -10**6
    curve = []
    for p in range(1, CAP+1):
        # The offset avoids negative intermediate values. A total is
        # at most 16*96 + 4*40. A residue count is at most 96.
        total = np.full(N, 4*(CAP-p), dtype=np.uint16)
        rows = []
        for j in range(p):
            sub = columns[j::p]
            n = len(sub)
            a = sub[0].copy()
            for col in sub[1:]:
                a += col
            if n >= 16:
                a = a.astype(np.uint16)
            rows.append((a, n))
            total += np.maximum(16*a, 13*(n-a))
        d = int(total.argmax())
        score = int(total[d])-4*CAP
        curve.append(score)
        if score > top:
            top = score
            chart = d
            high = tuple(int(29*int(a[d]) > 13*n) for a, n in rows)
    return dict(chart=chart, word=high, scores=curve)


def plan(proposal, t, u):
    # Specify the high-weight neighborhood before seeing any answer.
    _, table, _ = neighborhoods()
    word = proposal["word"]
    return word[t % len(word)], int(table[u, proposal["chart"]])


def test_block(inputs, proposal, suffix):
    check(len(suffix) == LIMIT-TRAIN, "Test length")
    flags, charts, _ = neighborhoods()
    lookup = weights()[0]
    track = Track(inputs)
    track.counts += [N]*(TRAIN//BLOCK)
    earned = np.zeros(N, dtype=np.int32)
    outcomes, audit = [0, 0, 0], sha256()
    for t in range(TRAIN, LIMIT):
        pair = suffix[t-TRAIN]
        u = pair[0]
        mode, forecast = plan(proposal, t, u)
        v = pair[1]
        slot = READINGS[u].index(v)
        predicted = int(flags[forecast, slot])
        outcomes[(1 if mode else 2) if predicted == mode else 0] += 1
        audit.update(bytes([u, mode, forecast//256, forecast % 256, v]))
        earned += lookup[mode, forecast, slot][charts[u]]
        track.examine(t+1, earned >= THRESHOLD)
    check(sum(outcomes) == len(suffix), "Unscored forecast")
    return track, dict(scores_1_15_9=outcomes, forecast_sha=audit.hexdigest(),
                       accounts=sha256(earned.astype("<i4").tobytes()).hexdigest())


def observe(inputs, paid):
    proposal = fit(paid[:TRAIN])
    track, details = test_block(inputs, proposal, paid[TRAIN:])
    return proposal, track, details

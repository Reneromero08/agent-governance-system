"""Reopen tests at fixed budgets and fit clocks with or without a supplied cyclic order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from hashlib import sha256
import json

import numpy as np

from sensor import (ALL, BLOCK, HOME, LIMIT, N, NO, READINGS, STOPS, check, digest, forecast_masks,
                    packed, public, read, seal, universe, votes)
from collect import journal
from fresh import CHANNELS, streams
from wagers import (GRID, THRESHOLD, Reader, fit, lower, neighborhoods, ranks, weights)

FIVE = lower(500, 1)+1


def labels(hits, counts):
    # For each dictionary, mode 1 rather than 0 multiplies the likelihood
    # of phase j by 15^matches / 9^misses. Multiplying all ratios by
    # 9^LIMIT changes no order. Fix ties by the order of first appearance.
    values, rank = ranks()
    a = hits.astype(np.int32)
    code = a*(GRID+1) + (LIMIT-counts.astype(np.int32))[:, None]
    quality = rank[code].astype(np.int32)*11-np.arange(11, dtype=np.int32)[:, None]
    chosen = np.argpartition(quality.T, 7, axis=1)[:, 7:]
    high = np.take_along_axis(a.T, chosen, axis=1).sum(1)
    low = int(counts.sum())-counts[chosen].sum(1)-(a.sum(0)-high)
    score = rank[GRID*high+low]
    d = int(score.argmax())
    return sorted(chosen[d].tolist()), d


def proposal(history, unordered):
    # Refitting observes at most two completed blocks.
    _, _, hit = neighborhoods()
    counts = np.zeros(11, dtype=np.int16)
    a = np.zeros((11, N), dtype=np.uint8)
    for u, z, v in history[-2*BLOCK:]:
        a[z] += hit[u, v]
        counts[z] += 1
    if unordered:
        return labels(a, counts)
    offset, d = fit(a, counts)
    return sorted((offset+i) % 11 for i in range(4)), d


class Track:
    poll = Reader.poll

    def __init__(self, row):
        self.row = row
        self.buy = votes(row["menus"], row["offer"])
        self.forecasts = forecast_masks(row)
        self.step = 0
        self.record = {}
        self.exits = np.full(N, NO, dtype=np.uint8)
        self.counts = [N]
        self.poll(ALL)

    def examine(self, t, excluded):
        self.step = t
        np.minimum(self.exits, t, where=excluded, out=self.exits)
        alive = packed(self.exits == NO)
        if "map" not in self.record and "empty" not in self.record:
            self.poll(alive)
        elif alive == 0:
            self.record.setdefault("empty", t)
        if t % BLOCK == 0:
            self.counts.append(alive.bit_count())


def compare(row, observations, unordered):
    flags, charts, _ = neighborhoods()
    pay = weights()[0]
    first, reserve = Track(row), Track(row)
    balance = np.zeros(N, dtype=np.int32)
    minimum = balance.copy()
    completed = []
    books = []
    for start in STOPS[:-1]:
        seen = len({z for u, z, v in completed})
        high, best = proposal(completed, unordered) if start else ([], None)
        returned = [0, 0, 0, 0]
        # Largest increase from any eligible start, including this one.
        np.minimum(minimum, balance, out=minimum)
        for u, z, v in observations[start:start+BLOCK]:
            t = len(completed)+1
            # Tags are numbered on first appearance in the unordered arm.
            # The choice of weights uses only the proposal and current u,z.
            if best is None or (unordered and z >= seen):
                returned[3] += 1
            else:
                mode, pattern = int(z in high), int(charts[u, best])
                j = READINGS[u].index(v)
                returned[(1 if mode else 2) if flags[pattern, j] == mode else 0] += 1
                balance += pay[mode, pattern, j][charts[u]]
            if start:
                first.examine(t, balance >= THRESHOLD)
                reserve.examine(t, balance-minimum >= FIVE)
            completed.append((u, z, v))
        if not start:
            first.counts.append(N)
            reserve.counts.append(N)
        books.append([best, high, returned, sha256(balance.astype("<i4").tobytes()).hexdigest()])
    check(len(completed) == LIMIT and len(first.counts) == len(reserve.counts) == len(STOPS),
          "Incomplete comparison")
    return books, first, reserve


def evaluate(row, track):
    rec = track.record
    miss = int(track.exits[row["truth"]])
    wrong = []
    for k, val in (("move", [row["margin"] >= 0]),
                   ("forecast", [row["once"][row["edge"]], row["twice"][row["edge"]]]),
                   ("map", [row["truth"]])):
        if k in rec and rec[k][1:1+len(val)] != val:
            wrong.append(k)
            check(miss <= rec[k][0], "Wrong with true map retained")
    return dict(releases=rec, wrong=wrong, true_exit=miss, maps=track.counts,
                eliminations=sha256(track.exits.tobytes()).hexdigest())


def trial(i, row):
    observations, out = streams(i, row)
    out["i"] = i
    for k in CHANNELS:
        books, first, reserve = compare(public(row), observations[k], k == "unordered")
        out[k] = dict(books=books, first=evaluate(row, first), reserve=evaluate(row, reserve))
    return out


def records():
    data = (HOME/"heldout.jsonl").read_bytes().splitlines()
    check(len(data) == 240, "Missing records")
    return [json.loads(x) for x in data]


def run(write=False):
    rows = read("fresh.json")["cases"]
    data = bytearray()
    for i, row in enumerate(rows):
        data.extend(journal(trial(i, row)))
        if (i+1) % 30 == 0:
            print("Held-out schedules", i+1, flush=True)
    seal("heldout.jsonl", bytes(data), write)
    print("Held-out digest", digest("heldout.jsonl"), flush=True)

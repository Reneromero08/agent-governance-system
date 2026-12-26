"""Propagate time uncertainty, commit odds and challenge every candidate translation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from functools import cache
from hashlib import sha256

import numpy as np

from elapsed import BLOCK, N, READINGS, RULES, STEPS, TRAIN, check
from reserve import Track
from wagers import THRESHOLD, lower, neighborhoods

RATES = (0, 1, 2, 4, 8, 16)
UNIT = 88


def advance(rows):
    out = []
    for prev, rate in zip(rows, RATES):
        rest = 64-rate
        out.append([rest*prev[0]]+[rest*y+rate*x for x, y in zip(prev, prev[1:])]
                   + [rate*prev[-1]])
    return out


def distribution(rows):
    return [sum(column) for column in zip(*rows)]


@cache
def open_predictions():
    rows = [[1] for _ in RATES]
    sequence = []
    for _ in range(STEPS):
        rows = advance(rows)
        sequence.append(distribution(rows))
    return sequence


def nearest(prob, total):
    return (2*UNIT*prob+total)//(2*total)


class Clock:
    def __init__(self, word):
        self.rows = [[1] for _ in RATES]
        self.word = word
        self.t = 0
        self.modes = None

    def predict(self):
        check(self.modes is None and self.t < STEPS, "Out of order prediction")
        self.rows = advance(self.rows)
        self.modes = [self.word[(TRAIN+self.t+k) % len(self.word)] for k in range(self.t+2)]
        mass = distribution(self.rows)
        high = sum(n for n, b in zip(mass, self.modes) if b)
        return nearest(high, sum(mass))

    def see(self, adjacent):
        check(self.modes is not None, "Response before prediction")
        values = (1, 15) if adjacent else (9, 1)
        weights = [values[b] for b in self.modes]
        self.rows = [[a*b for a, b in zip(row, weights)] for row in self.rows]
        self.modes = None
        self.t += 1
        return distribution(self.rows)


def prices(h):
    return UNIT+14*h, 9*UNIT-8*h


@cache
def accounts():
    # Geometrically a test needs only the overlap between proposed and
    # tested neighborhoods, and the two memberships of the paid partner.
    flags = neighborhoods()[0]
    overlap = flags @ flags.T
    # Code 5..9 means that the tested map counts a neighbor.
    index = np.ascontiguousarray(overlap[:, None, :]+5*flags.T[None, :, :])
    lut = np.zeros((UNIT+1, 2, 10), dtype=np.int16)
    exact = {}
    for h in range(UNIT+1):
        a, b = prices(h)
        check(4*a+7*b == 67*UNIT, "Probability mass")
        for hit, val in enumerate((b, a)):
            for code in range(10):
                size, n = (4, code-5) if code >= 5 else (7, 4-code)
                if (hit and not n) or (not hit and n == size):
                    continue
                key = size*val, n*a+(size-n)*b
                if key not in exact:
                    exact[key] = lower(*key)
                z = exact[key]
                check(-32768 <= z < 32768 and abs(z)*STEPS < 2**31, "Account range")
                lut[h, hit, code] = z
    return index, lut


def observe(inputs, fit, stream, rule, gaps=None):
    timed = rule == "timed"
    check(rule in RULES and (timed == (gaps is not None)), "Side information")
    check(len(stream) == STEPS and (not timed or len(gaps) == STEPS), "Budget")
    flags, charts, _ = neighborhoods()
    index, lut = accounts()
    record = Track(inputs)
    record.counts += [N]*(TRAIN//BLOCK)
    balance = np.zeros(N, dtype=np.int32)
    word = fit["word"]
    clock = Clock(word) if rule == "tracking" else None
    offset = 0
    odds, estimates, charges = bytearray(), bytearray(), []
    alarm = None
    for t, pair in enumerate(stream):
        u = pair[0]
        chart = int(charts[u, fit["chart"]])
        if clock:
            h = clock.predict()
        elif rule == "open":
            mass = open_predictions()[t]
            w = sum(n for k, n in enumerate(mass) if word[(TRAIN+t+k) % len(word)])
            h = nearest(w, sum(mass))
        else:
            if timed:
                check(gaps[t] in (0, 1), "Bad interval")
                offset += gaps[t]
            h = UNIT*word[(TRAIN+t+offset) % len(word)]
        # The pair's second field is first read after committing h.
        odds.append(h)
        slot = READINGS[u].index(pair[1])
        hit = int(flags[chart, slot])
        charges.append(prices(h)[1-hit])
        payout = lut[h, hit, index[chart, slot]]
        balance += payout[charts[u]]
        record.examine(TRAIN+t+1, balance >= THRESHOLD)
        if clock:
            mass = clock.see(hit)
        if clock or rule == "open":
            estimates.append(mass.index(max(mass)))
            if alarm is None and 10*mass[0] <= sum(mass):
                alarm = t
        else:
            estimates.append(offset)
    return record, dict(high=odds.hex(), estimated=estimates.hex(), alarm=alarm,
                        account_digest=sha256(balance.astype("<i4").tobytes()).hexdigest()), charges

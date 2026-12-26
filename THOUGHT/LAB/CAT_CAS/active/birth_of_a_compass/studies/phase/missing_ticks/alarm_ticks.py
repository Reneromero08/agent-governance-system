"""Challenge the full periodic no-gap family using a predictable hit probability.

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
import json
from random import Random
from statistics import median

import numpy as np

from elapsed import (EDGES, GAPS, HOME, PINS, TRAIN, borrow, cases, check, digest, draw, encode,
                     journal, seal, source_hashes, universe)
from filter_ticks import RATES, UNIT, nearest
from wagers import THRESHOLD, lower

LOCK = {
    "ALARM.md": "49b5833aaadd523bc701479df5ff43ea44a9f8403b88586d60ac95b9318c61e7",
    "scores.json": "630abf3b6c248ebc4aef1ace16f444d64c42933f280d3792ef00519f05909b37",
}
LENGTH = 384
CAP = 40
ARMS = ("regular", "single", "sparse", "dense")
WATCH = ("posterior", "informed", "broad")
HORIZONS = (96, 192, 384)


@cache
def no_skip_mass(n):
    return sum((64-r)**n for r in RATES)


def fold(word, hits):
    # Paths with equal skipped count modulo the fitted period have
    # identical next emissions. Track the zero-skip subset separately.
    rows = [[1]+[0]*(len(word)-1) for _ in RATES]
    nominal, odds, alarm = 1, [], None
    for t in range(len(hits)):
        a = (TRAIN+t) % len(word)
        modes = word[a:]+word[:a]
        pred = [[(64-r)*x+r*y for x, y in zip(row, row[-1:]+row[:-1])]
                for r, row in zip(RATES, rows)]
        m = list(map(sum, zip(*pred)))
        odds.append(nearest(sum(n for n, b in zip(m, modes) if b), sum(m)))
        hit = hits[t]
        weights = (1, 15) if hit else (9, 1)
        q = [weights[b] for b in modes]
        rows = [[x*y for x, y in zip(row, q)] for row in pred]
        nominal *= q[0]
        if alarm is None and 10*nominal*no_skip_mass(t+1) <= sum(map(sum, rows)):
            alarm = t+1
    return odds, alarm


def upper(a, b):
    return -lower(b, a)


@cache
def grids():
    # Per-event lower logs for the alternative, upper logs for the
    # fixed null. Even impossible overlaps are included conservatively.
    wagers = []
    for h in range(UNIT+1):
        n = 4*(UNIT+14*h)
        wagers.append([lower(UNIT*67-n, UNIT*67), lower(n, UNIT*67)])
    slopes = []
    for shared in range(0, 49, 2):
        a, b = 48+14*shared, 432-8*shared
        slopes.append([upper(x, 804) for x in (a, 804-a, b, 804-b)])
    tables = np.asarray(slopes, dtype=np.int32)
    h = np.arange(LENGTH+1, dtype=np.int32)[None, :, None]
    m = np.arange(LENGTH+1, dtype=np.int32)[:, None, None]-h
    hi, lo, other, rest = tables.T
    best = np.maximum(hi*h+lo*m, other*h+rest*m)
    increments = np.stack([best-np.roll(best, 1, 0),
                           best-np.roll(best, (1, 1), (0, 1))], axis=0)
    check(max(abs(v) for row in wagers+slopes for v in row)*LENGTH*2 < 2**31, "Log range")
    return np.asarray(wagers, dtype=np.int32), increments


def boundaries(hits, odds, period):
    # For each p gather running counts in the current residue.
    # A single update changes only that residue's maximizing score.
    wagers, increments = grids()
    n = len(hits)
    check(len(odds) == n and 0 < n <= LENGTH and 1 <= period <= CAP, "Length")
    hit = np.asarray(hits, dtype=np.int32)
    charged = np.cumsum(wagers[odds, hit], dtype=np.int32)
    totals = np.arange(n)[:, None]//np.arange(1, CAP+1)+1
    counts = np.empty((n, CAP), dtype=np.int32)
    padded = np.zeros(n+CAP, dtype=np.int32)
    padded[:n] = hit
    for p in range(1, CAP+1):
        a = padded[:((n+p-1)//p)*p].reshape(-1, p)
        counts[:, p-1] = np.cumsum(a, axis=0, dtype=np.int32).reshape(-1)[:n]
    delta = increments[hit[:, None], totals, counts]
    running = np.cumsum(delta, axis=0, dtype=np.int32)
    best = running.max(axis=2)
    return charged-best.max(axis=1), charged-best[:, period-1]


def generate(i):
    game, fit, word = cases()[i]
    true = universe()[0][game["truth"]].tolist()
    r = Random(792319000+i)
    gap = r.choice(GAPS)
    coins = [r.randrange(16) for _ in range(LENGTH)]
    steps = dict(regular=[0]*LENGTH, single=[int(t == gap) for t in range(LENGTH)],
                 sparse=[int(a < 1) for a in coins], dense=[int(a < 4) for a in coins])
    raw, counts = [], [0]*4
    for t in range(LENGTH):
        u, ticket = r.randrange(12), r.randrange(67)
        row = [u]
        for j, k in enumerate(ARMS):
            counts[j] += steps[k][t]
            high = word[(TRAIN+t+counts[j]) % len(word)]
            row.append(draw(true, u, ticket, high))
        raw.append(row)
    paid, receipt = borrow(np.asarray(raw, dtype=np.uint8), 792319300+i)
    return steps, paid.tolist(), receipt


def first(levels):
    index = np.flatnonzero(levels >= THRESHOLD)
    return int(index[0])+1 if len(index) else None


def trial(i):
    _, fit, word = cases()[i]
    steps, paid, receipt = generate(i)
    d = [set(EDGES[x]) for x in universe()[0][fit["chart"]]]
    row = dict(i=i, receipt=receipt, paid=sha256(encode(paid)).hexdigest())
    for j, k in enumerate(ARMS):
        hits = [int(bool(d[y[0]] & d[y[j+1]])) for y in paid]
        odds, alert = fold(fit["word"], hits)
        broad, informed = boundaries(hits, odds, len(word))
        check((broad <= informed).all(), "Nested nulls")
        row[k] = dict(posterior=alert, broad=first(broad), informed=first(informed),
                      first=steps[k].index(1)+1 if any(steps[k]) else None,
                      bits=bytes(hits).hex(), predictions=bytes(odds).hex(),
                      levels=sha256(np.stack([broad, informed]).astype("<i4").tobytes()).hexdigest())
    return row


def batch(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Follow-up inputs")
    out = bytearray()
    for i in range(len(cases())):
        out.extend(journal(trial(i)))
        if (i+1) % 40 == 0:
            print("Fresh alarm cases", i+1, flush=True)
    seal("alarms.jsonl", bytes(out), write)
    print(digest("alarms.jsonl"), flush=True)


def signals(rows, arm, rule, cutoff):
    fired = [r[arm] for r in rows if (r[arm][rule] or LENGTH+1) <= cutoff]
    lags = [d[rule]-d["first"]+1 for d in fired if d["first"] is not None and d[rule] >= d["first"]]
    return dict(n=len(rows), total=len(fired), before=len(fired)-len(lags),
                after=len(lags), missed=len(rows)-len(fired), median=median(lags) if lags else None)


def records():
    return [json.loads(line) for line in (HOME/"alarms.jsonl").read_bytes().splitlines()]


def report(write=False):
    data = records()
    check([r["i"] for r in data] == list(range(240)), "Missing alarm")
    cohorts = {"all": data, "exact": [], "imperfect": []}
    for r, (game, fit, word) in zip(data, cases()):
        good = fit["chart"] == game["truth"] and fit["word"] == word
        cohorts["exact" if good else "imperfect"].append(r)
    values = {key: {s: {k: [signals(rows, s, k, t) for t in HORIZONS] for k in WATCH}
                    for s in ARMS} for key, rows in cohorts.items()}
    a = values["all"]
    success = a["sparse"]["broad"][0]["after"] > a["regular"]["broad"][0]["total"]
    rec = dict(hashes=source_hashes(HOME, [*PINS, *LOCK, "elapsed.py", "filter_ticks.py",
                                            "alarm_ticks.py", "alarms.jsonl"]),
               passed=success, horizons=HORIZONS, results=values)
    seal("alarm_scores.json", rec, write)
    for key, group in a.items():
        print(key, {rule: [(v["before"], v["after"]) for v in table]
                    for rule, table in group.items()}, flush=True)
    return rec

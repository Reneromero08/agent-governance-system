"""Price frozen predictions on every unqueried intervention of sizes five through seven.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from statistics import median

import numpy as np

from repair_source import HOME, check, digest, read, rows, seal, source_hashes
from blind_maps import image_table, masks, response
from cube import recover
from learner_repair import BLOCK, LIMIT, Q
from private_repair import PANELS, TYPES, secret
from world_repair import lower, physical, private

LOCK = "d05677e3e83445201160d1aa16d9bbdc9ccd17b66ea92a82e1ad5fbf4fd0bcc4"
HELD = [s for k in (5, 6, 7) for s in masks(11, k)]


@cache
def gram():
    tagged = physical()
    table = image_table(11, [f for _, _, f in tagged])
    b = np.zeros((len(tagged), 11), dtype=np.int64)
    for j, (parity, offset, _) in enumerate(tagged):
        b[j, offset] = 1-2*parity
    g = np.zeros((11, 11), dtype=np.int64)
    for s in HELD:
        _, _, delta = response(table[s], b)
        g += delta.T @ delta
    check(int(abs(g).sum())*(2*Q)**2 < 2**63, "Integer pricing overflow")
    return g, len(HELD)*(2*len(b)*Q)**2


def physical_coordinates(panel, family, basis):
    tag = {f: (bit, phase) for bit, phase, f in physical(*private(panel))}
    t = np.zeros_like(basis)
    for j, f in enumerate(family):
        bit, phase = tag[f]
        t[j, phase] = 1-2*bit
    c = (t.T @ basis)//16
    check(np.array_equal(t @ c, basis), "Wrong basis")
    return c


def price(truth, estimate):
    g, den = gram()
    d = truth-estimate
    best = int(truth @ g @ truth)
    gain = best-int(d @ g @ d)
    return F(best, den), F(gain, den)


def records():
    check(digest("frozen.json") == LOCK, "Broken forecast lock")
    files = read("frozen.json")["hashes"]
    check(source_hashes(HOME, files) == files, "Frozen input drift")
    logs = rows("forecasts.jsonl")
    check([(r["panel"], r["slot"]) for r in logs] ==
          [(p, j) for p in range(PANELS) for j in range(len(TYPES))], "Incomplete charts")
    for row in logs:
        p, s = row["panel"], row["slot"]
        if s == 0:
            prior, _ = lower(*private(p), seed=p+1)
            family, _, b, _, _ = recover(prior)
            transform = physical_coordinates(p, family, b)
        check(row["design"]["basis"] == sha256(b.astype("<i8").tobytes()).hexdigest(),
              "Different prediction coordinates")
        kind, bias = secret(p, s)
        for arm, snapshots in row["arms"].items():
            for end, fields in snapshots.items():
                w = transform @ np.array(fields["weights"], dtype=np.int64)
                n, alarm = fields["n"], fields["alarm"]
                check(n == ((alarm or LIMIT) if end == "stopped" else int(end))
                      and n % BLOCK == 0 and n*132 == fields["charged"]
                      and (not alarm or alarm <= n) and (alarm or not w.any())
                      and max(abs(w)) <= Q, "Improper stopping, cost or probability")
                best, score = price(bias*(Q//2), w)
                yield (kind, arm, end), (n, alarm, fields["informative"], best, score)


def summary(data):
    n = len(data)
    times, alarms, used, best, gains = zip(*data)
    limit, actual = sum(best)/n, sum(gains)/n
    return dict(n=n, alarms=sum(bool(a) for a in alarms),
                mean_laps=sum(times)/n, mean_bits=sum(times)*132/n, median_laps=median(times),
                mean_informative=sum(used)/n, positive=sum(g > 0 for g in gains),
                available=str(limit), gain=str(actual),
                recovery=round(float(actual/limit), 9) if limit else None)


def run(write=False):
    values = defaultdict(list)
    for key, score in records():
        values[key].append(score)
    scores = {kind: {arm: {end: summary(values[kind, arm, end])
                           for end in ("stopped", "256", "2048")}
                     for arm in ("designed", "random")} for kind in TYPES}
    g, den = gram()
    data = dict(hashes=source_hashes(HOME, ["frozen.json", "score_repair.py"]),
                interventions=len(HELD), gram=g.tolist(), denominator=den, cases=scores)
    seal("scores.json", data, write)
    return data

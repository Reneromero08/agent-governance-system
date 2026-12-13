"""Compare paid small-set calibration to truth and price the sealed predictions.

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
from math import ceil, comb

import numpy as np

from repair_source import HOME, check, digest, read, rows, seal, source_hashes
from blind_maps import candidates, image_table, kernel, response
from freeze_support import CHARTS
from learner_repair import LIMIT, Q
from private_repair import TYPES, secret
from score_repair import HELD, physical_coordinates, price, summary
from support_repair import healthy, questions
from world_repair import lower, physical, private

LOCK = "c3bdd03456769b1a48eda0032ffc45dfb13b9ec16e89538cba861f2e041b3c57"
CAL = (55*1536+384)*11*32


def tails():
    def cdf(p, x):
        return F(sum(comb(32, j)*p**j*(67-p)**(32-j) for j in range(x+1)), 67**32)

    h, l, good = F(17, 10**6), F(35, 10**7), F(864, 1000)
    check(cdf(30, 3) < h and 1-cdf(2, 7) < l, "Misclassification bound")
    for k in (2, 3):
        check((1-cdf(30, 7))**k * cdf(2, 3)**(11-k) > good, "Retention")
    # Round each upper bound *up*, in trillionths, with integer arithmetic.
    bad = (55*1536+384)*(27*h*l+15*h*h)
    miss = 55*44*(1-good/88)**1536
    last = 11*(1-good/22)**384
    fees = [ceil(x*10**12) for x in (bad, miss, last)]
    return dict(scale=10**12, false=fees[0], missing_pairs=fees[1],
                missing_triple=fees[2], total=sum(fees))


def standard():
    actual, _ = lower()
    paired = {s: set(row) for s, row in actual.items() if s.bit_count() == 2}
    family = candidates(11, paired)
    twin, counts = questions(paired, family)
    check(all(len(x) <= 44 and min(actual[s].values()) >= F(1, 44)
              for s, x in paired.items()), "Pair support floor")
    choices = []
    for s, size in counts.items():
        keep = candidates(11, {**paired, s: set(actual[s])})
        win = size == max(counts.values())
        correct = keep == sorted(f for _, _, f in physical())
        check(win == correct and len(actual[s]) == 11 and min(actual[s].values()) == F(1, 11),
              "Triple selection")
        choices.append(dict(mask=s, possible=size, survivors=len(keep), wins=win))
    return dict(paired=len(family), swaps=twin, choices=choices, winning=sum(x["wins"] for x in choices))


@cache
def grams():
    fs = physical()
    t = image_table(11, [f for _, _, f in fs])
    b = np.zeros((len(fs), 11), dtype=np.int64)
    for i, (z, r, _) in enumerate(fs):
        b[i, r] = 1-2*z
    out = {}
    for k in (5, 6, 7):
        g = np.zeros((11, 11), dtype=np.int64)
        keys = [s for s in HELD if s.bit_count() == k]
        for s in keys:
            _, _, d = response(t[s], b)
            g += d.T @ d
        out[k] = g, len(keys)*(352*Q)**2
    return out


def by_size(y, w):
    for k, (g, den) in grams().items():
        best = int(y @ g @ y)
        yield k, (F(best, den), F(best-int((y-w) @ g @ (y-w)), den))


def reports():
    check(digest("support_lock.json") == LOCK, "Unlocked support forecasts")
    hashes = read("support_lock.json")["hashes"]
    check(source_hashes(HOME, hashes) == hashes, "Support input drift")
    rr = rows("new_forecasts.jsonl")
    check([r["panel"] for r in rr] == list(CHARTS), "Incomplete calibration")
    return rr


def run(write=False):
    data, detail, charts = defaultdict(list), defaultdict(list), []
    for r in reports():
        p = r["panel"]
        actual, _ = lower(*private(p))
        receipts = r["receipts"]
        seen = {x["input"] for x in receipts}
        row = dict(panel=p, cost=r["cost"], refused=r.get("refusal"),
                   accepted=sum(a["used"] for a in receipts),
                   wrong_support=sum(set(a["support"]) != actual[a["input"]].keys()
                                     for a in receipts))
        charts.append(row)
        if row["refused"]:
            continue
        family = list(map(tuple, r["maps"]))
        prior = healthy(family)
        row.update(wrong_prior=sum(prior[s] != actual[s] for s in actual),
                   correct_unseen_triples=sum(prior[s] == actual[s] for s in actual
                                              if s.bit_count() == 3 and s not in seen))
        check(row["cost"] == CAL and len(seen) == 56 and len(r["paths"]) == 6,
              "Incomplete readings")
        if row["wrong_prior"] or family != sorted(f for _, _, f in physical(*private(p))):
            row.update(unscored=True)
            continue
        b, _, _ = kernel(image_table(11, family), prior)
        check(sha256(b.astype("<i8").tobytes()).hexdigest() == r["basis"], "Changed basis")
        transform = physical_coordinates(p, family, b)
        for slot, snaps in enumerate(r["paths"]):
            kind, bias = secret(p, slot)
            y = bias*(Q//2)
            for end, f in snaps.items():
                w = transform @ np.array(f["weights"], dtype=np.int64)
                n, a = f["n"], f["alarm"]
                check(n == ((a or LIMIT) if end == "stopped" else int(end)) and
                      f["charged"] == 132*n and (a or not w.any()), "Checkpoint")
                data[kind, end].append((n, a, f["informative"], *price(y, w)))
                if kind == "balanced" and end == str(LIMIT):
                    for k, v in by_size(y, w):
                        detail[k].append((n, a, f["informative"], *v))
    cases = {kind: {end: summary(data[kind, end]) if data[kind, end] else None
                    for end in ("stopped", "256", "2048")} for kind in TYPES}
    out = dict(hashes=source_hashes(HOME, ["support_lock.json", "score_support.py"]),
               calibration=CAL, single=CAL+132*LIMIT, shared_six=CAL+6*132*LIMIT,
               bound=tails(), standard=standard(), charts=charts, cases=cases,
               balanced={str(k): summary(x) for k, x in detail.items()})
    seal("calibrated.json", out, write)
    return out

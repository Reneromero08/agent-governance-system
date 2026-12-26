"""Deliver a noisy bit only after the orders are sealed and evaluate every channel outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
import json
from random import Random

import numpy as np

from orders import RATES, check_file, pilots
from panels import HOME, TEST, cases, check, digest, encode, journal, seal, source_hashes
from policy import FEES, FIRST, WIDTHS, decode, send, values

LOCK = "f70343b7f1d7313107e5879ade2288c4e73c0fa676a480c50773a29e21be3143"
METHODS = ("compass", "never", "always", "width", "balance", "pooled")
SHAPE = (len(TEST), 2, 5, 4, len(METHODS), 4, 2)


def orders():
    check(digest("locked.json") == LOCK, "Different orders")
    check_file("locked.json")
    with (HOME/"orders.jsonl").open("rb") as f:
        for line in f:
            yield json.loads(line)


def partner(s, t, first, middle):
    # Supply the agreed correspondence for the partitions. The next
    # reader can inspect the permitted prefix in its own conventions.
    rng = Random(5850000000+100*s+t)
    permutation = rng.sample(range(8), 8)
    def move(col):
        return sum(((col >> i) & 1) << r for i, r in enumerate(permutation)) ^ (255*rng.getrandbits(1))
    return tuple(map(move, first)), tuple(map(move, middle))


def deliver(pair, e, rate, score, options, middle):
    a, b = divmod(pair, 16)
    bit = send(options[a], options[b], middle)
    check(bit == int(score[b] > score[a]), "Helper disagrees after relabeling")
    return (4-rate)*score[decode(pair, e, bit)] + rate*score[decode(pair, e, 1-bit)]


def score_trials(write=False):
    frozen = orders()
    out = np.zeros(SHAPE, dtype=np.int64)
    for s, t, first, middle, _ in cases(TEST):
        own = values(first, middle)
        options, other = partner(s, t, first, middle)
        for x, n in enumerate(FIRST):
            for r, (rate, e) in enumerate(zip(RATES, pilots(s), strict=True)):
                a, b, c, d, plans = next(frozen)
                check([a, b, c, d] == [s, t, n, e], "Mismatched order")
                for y, (k, v, order) in enumerate(zip(WIDTHS, own, plans, strict=True)):
                    single, pair, buying, alt, other_buy, width, balance = order
                    check(0 <= single < n and all(0 <= i <= j < n for i, j in
                          (divmod(pair, 16), divmod(alt, 16))), "Unavailable site")
                    solo = 4*v[single]
                    # The always-buy control orders the same pair every time.
                    reply = deliver(pair, e, rate, v, options[:n], other[:k])
                    alt_reply = deliver(alt, e, rate, v, options[:n], other[:k]) if other_buy else 0
                    totals = out[s-TEST.start, x, y, r]
                    for m, mask in enumerate((buying, 0, 15, width, balance, other_buy)):
                        for f in range(4):
                            ask = (mask >> f) & 1
                            totals[m, f, 0] += ask
                            totals[m, f, 1] += (alt_reply if m == 5 else reply) if ask else solo
    check(next(frozen, None) is None, "Extra order")
    seal("streams.jsonl", journal(out.tolist()), write)
    hashes = source_hashes(HOME, ["streams.jsonl", "locked.json", "score.py"])
    seal("scores.json", encode(dict(hashes=hashes, shape=SHAPE, methods=METHODS,
                                    axes=["stream", "first", "middle", "rate", "method", "fee", "metric"],
                                    fees_256=FEES, first=FIRST, middle=WIDTHS, rates_4=RATES,
                                    metrics=["asked", "repair_units_32"])), write)
    print("Scored", digest("scores.json"), flush=True)


def load():
    check_file("scores.json")
    with (HOME/"streams.jsonl").open("rb") as f:
        out = np.array([json.loads(line) for line in f], dtype=np.int64)
    check(out.shape == SHAPE and np.all(out >= 0) and np.all(out[..., 0] <= 32)
          and np.all(out[..., 1] <= 32*32), "Invalid trial counts")
    check(np.all(out[..., 1, :, 0] == 0) and np.all(out[..., 2, :, 0] == 32), "Control orders")
    check(np.all(np.diff(out[..., 0], axis=-1) <= 0), "Increasing fee raised demand")
    return out

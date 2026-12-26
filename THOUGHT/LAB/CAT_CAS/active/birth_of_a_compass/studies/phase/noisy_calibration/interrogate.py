"""Compare paid queries without showing outcomes to the chooser or truth to the filter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from random import Random

import numpy as np

from family_maps import (ADJ, ALL, ARMS, HOME, N, PAIRS, ROUNDS, SEED, agreements, borrow, check,
                         encode, packed, pick, read, seal, source_hashes, step, unanimous, universe)
from handshake import forecast_masks, votes

MISS = ROUNDS+1
BUDGETS = (0, 4, 8, 12, 16, 20, 24, 32, 40, 48)


def schedule(n, truth):
    r = Random(SEED*1000+600+n)
    actual = universe()[0][truth]
    adjacent = ADJ[np.ix_(actual, actual)]
    fault = r.randrange(8)
    options = []
    for k in range(ROUNDS):
        row = []
        for _ in range(2):
            u = r.randrange(12)
            pool = [v for v in range(12) if u != v and bool(adjacent[u, v]) == (k != fault)]
            check(len(pool) == (7 if k == fault else 4), "Reply law")
            row.append((u, r.choice(pool)))
        options.append(row)
    observed, loan = borrow(np.asarray(options, dtype=np.uint8), SEED*1000+900+n)
    return observed.tolist(), fault+1, loan


def interview(arm, buy, forecasts, prompts, ask):
    # No chart, game history, fault position or unbought reply here.
    zero = one = ALL
    fits = agreements()
    response = naive = None
    start = when = guess = whole = predict = MISS
    steps = []
    at_move = trust = None
    remain = []
    for t in range(ROUNDS+1):
        if t:
            first = prompts[t-1]
            j = pick(arm, one, buy, first)
            u, v = first[j], ask(t-1, j)
            steps.append((u, v))
            zero, one = step(zero, one, fits[u][v])
        count = one.bit_count()
        check(count and zero & one == zero, "Inconsistent one-fault record")
        if response is None:
            response = unanimous(one, buy)
            if response is not None:
                when, at_move = t, count
        if naive is None:
            naive = unanimous(zero, buy)
            if naive is not None:
                guess, trust = t, zero.bit_count()
        if predict == MISS and any(one & group == one for group in forecasts):
            predict = t
        if count == 1 and whole == MISS:
            whole = t
        if zero == 0 and start == MISS:
            start = t
        if t in BUDGETS:
            remain.append(count)
    return dict(move=when, answer=response, maps=at_move, forecast=predict, whole=whole,
                naive=guess, trusting=naive, naive_maps=trust, empty=start, remaining=remain,
                transcript="".join(format(x, "x") for pair in steps for x in pair))


def trace(record):
    s = record["transcript"]
    return [(int(s[i], 16), int(s[i+1], 16)) for i in range(0, len(s), 2)]


@cache
def violations():
    # Independent arrays. Rebuild adjacency directly by shared endpoints.
    from family_maps import EDGES
    physical = np.array([[int(len(set(a) & set(b)) != 1) for b in EDGES] for a in EDGES],
                        dtype=np.uint8)
    table, _ = universe()
    return {(i, j): physical[table[:, i], table[:, j]] for i, j in PAIRS}


def audit(record, truth, buy, forecasts, fault):
    # Direct mismatch counts at all first times and the preceding round.
    # Every reported event is monotone on nested, nonempty families.
    count = np.zeros(N, dtype=np.uint8)
    pairs = trace(record)
    check(len(pairs) == ROUNDS, "Length")
    checkpoints = set(BUDGETS)
    for key in ("move", "forecast", "whole", "naive", "empty"):
        checkpoints.update([record[key]-1, record[key]])
    table = violations()
    for t in range(ROUNDS+1):
        if t:
            i, j = sorted(pairs[t-1])
            count += table[i, j]
            check(int(count[truth]) == int(t >= fault), "True dictionary")
        if t not in checkpoints:
            continue
        one, zero = packed(count <= 1), packed(count == 0)
        check((one.bit_count() == 1) == (record["whole"] <= t), "Recovery")
        check((zero == 0) == (record["empty"] <= t), "Empty")
        if t in BUDGETS:
            check(one.bit_count() == record["remaining"][BUDGETS.index(t)], "Survivors")
        if t == record["move"]:
            check(record["maps"] == one.bit_count(), "Early release")
        if t == record["naive"]:
            check(record["naive_maps"] == zero.bit_count(), "Early trusting release")
        check(unanimous(one, buy) == (record["answer"] if t >= record["move"] else None),
              "Unanimity")
        check((unanimous(one, buy) is not None) == (t >= record["move"]), "Move timing")
        if zero:
            check(unanimous(zero, buy) == (record["trusting"] if t >= record["naive"] else None),
                  "Naive vote")
            check((unanimous(zero, buy) is not None) == (t >= record["naive"]), "Naive timing")
        check(any(one & g == one for g in forecasts) == (t >= record["forecast"]), "Forecast")
    check(record["answer"] in (None, bool(buy >> truth & 1)), "False certificate")
    return len([x for x in checkpoints if 0 <= x <= ROUNDS])


def trial(n, row):
    events, fault, loan = schedule(n, row["truth"])
    first = [[u for u, v in pair] for pair in events]
    buy = votes(row["menus"], row["offer"])
    groups = forecast_masks(row)
    out = dict(fault=fault, tape=loan, yes=buy.bit_count(), order=n)
    for arm in ARMS:
        val = interview(arm, buy, groups, first, lambda i, j: events[i][j][1])
        val["recounts"] = audit(val, row["truth"], buy, groups, fault)
        out[arm] = val
    return out


def summarize(pairs):
    out = {}
    for arm in ARMS:
        rr = [b[arm] for a, b in pairs]
        gold = [a["margin"] >= 0 for a, b in pairs]
        stats = dict(n=len(rr), buy=sum(gold), ties=sum(a["margin"] == 0 for a, b in pairs),
                     early=sum((r["maps"] or 0) > 1 for r in rr),
                     buys=sum(r["answer"] is True for r in rr),
                     waits=sum(r["answer"] is False for r in rr),
                     wrong=sum(r["answer"] not in (None, g) for r, g in zip(rr, gold)),
                     wrong_naive=sum(r["trusting"] not in (None, g) for r, g in zip(rr, gold)),
                     move_first=sum(r["move"] < r["forecast"] for r in rr),
                     forecast_first=sum(r["move"] > r["forecast"] for r in rr))
        for key in ("move", "forecast", "whole", "naive", "empty"):
            vals = [r[key] for r in rr]
            stats[key] = dict(coverage=[sum(t <= k for t in vals) for k in BUDGETS],
                              total=sum(vals), missing=vals.count(MISS))
        out[arm] = stats
    for other in ("first", "geometry"):
        delta = [b[other]["move"]-b["action"]["move"] for a, b in pairs]
        out["action_vs_"+other] = dict(earlier=sum(k > 0 for k in delta),
                                       equal=delta.count(0), later=sum(k < 0 for k in delta),
                                       saved=sum(delta))
    return out


def reports(packets, runs):
    d = list(zip(packets[:10], runs[:10], strict=True))
    fresh = list(zip(packets[10:], runs[10:], strict=True))
    ambiguous = [(a, b) for a, b in fresh if 0 < b["yes"] < N]
    strict = [(a, b) for a, b in ambiguous if a["margin"] != 0]
    return dict(diagnostics=summarize(d), fresh=summarize(fresh), ambiguous=summarize(ambiguous),
                strict=summarize(strict), budgets=BUDGETS, draws=sum(a["draws"] for a, b in fresh),
                recounted=sum(r[arm]["recounts"] for r in runs for arm in ARMS))


def run(write=False):
    packets = read("packets.json")["cases"]
    runs = []
    for i, row in enumerate(packets):
        runs.append(trial(i, row))
        if (i+1) % 50 == 0:
            print("Matched trials", i+1, flush=True)
    agg = reports(packets, runs)
    rec = dict(hashes=source_hashes(HOME, ["packets.json", "interrogate.py"]),
               runs=runs, summary=agg)
    seal("trials.json", rec, write)
    for arm in ARMS:
        stats = agg["ambiguous"][arm]
        print(arm, stats["move"], "early", stats["early"], "naive errors", stats["wrong_naive"])
    return rec

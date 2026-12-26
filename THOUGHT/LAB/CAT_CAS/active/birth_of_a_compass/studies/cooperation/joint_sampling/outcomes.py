"""Price the four controllers and inspect the cases hidden from every pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from collections import Counter
import numpy as np

from buyer import ARMS
from source import HOME, POPULATIONS, REPS, TWINS, check, digest, encode, lines, seal, source_hashes

PIN = "564daf31fff3b63b4233deb1f93e8c7d9fd98836171c7d45cfa943c732d4ec62"
SEED = 6100000000


def profitable(support):
    # Price the actual repair gain using the best pair, before taking any fee.
    best = max(sum(8 if x & menu else 6 for x in support) for menu in (3, 5, 6))
    three = sum(8 if x else 6 for x in support)
    check(three-best in (0, 2), "Different gain")
    return three-best > 1


def unpack(trace):
    return [(int(a), int(b)) for a, b in zip(trace[::2], trace[1::2], strict=True)]


def metrics(answer, reason, trace, goal):
    calls = unpack(trace)
    cost = sum(a.bit_count() for a, _ in calls)
    correct, wrong = int(answer == goal), int(answer is not None and answer != goal)
    triple = [j for j, (a, _) in enumerate(calls) if a == 7]
    return [correct, wrong, int(answer is None), int(reason == "flat"), cost, len(calls),
            int(bool(triple)), len(triple), int(bool(triple) and triple[0] > 0),
            160*(correct-9*wrong)-cost]


def summarize(rows):
    total = rows.sum(axis=0)
    summary = {}
    for arm, v in zip(ARMS, total, strict=True):
        correct, wrong, defer, flat, cost, queries, bought, triple, later, value = map(int, v)
        n = correct+wrong+defer
        summary[arm] = dict(right=correct, wrong=wrong, withheld=defer, no_gain=flat, n=n, menus=queries,
                            total_packets=cost, mean_packets=cost/n, with_triples=bought,
                            triples=triple, delayed=later, net=value/(n*160),
                            fee_sensitivity={str(rate): (correct-9*wrong-cost/rate)/n
                                             for rate in (72, 320, 640)})
    return summary


def paired(rows):
    scores = rows[:, :, -1].reshape(REPS, len(POPULATIONS), len(ARMS)).sum(axis=1)
    diffs = scores[:, :1]-scores[:, 1:]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(REPS, size=(10000, REPS))
    samples = diffs[idx].sum(axis=1)/(len(rows)*160)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return {arm: dict(mean=float(diffs[:, i].sum()/(len(rows)*160)), interval=bounds[:, i].tolist())
            for i, arm in enumerate(ARMS[1:])}


def report(write=False):
    check(digest("decisions.json") == PIN, "Different frozen decisions")
    data, index, history = [], [], Counter()
    for i, (j, *entries) in enumerate(lines("decisions.jsonl")):
        check(i == j, "Wrong order")
        support = POPULATIONS[i % len(POPULATIONS)]
        goal = profitable(support)
        index.append(support)
        data.append([metrics(*e, goal) for e in entries])
        history[entries[0][2][:1]] += 1
    rows = np.array(data, dtype=np.int64)
    check(rows.shape == (4480, 4, 10), "Incomplete results")
    select = lambda f: summarize(rows[[f(s) for s in index]])
    vs = paired(rows)
    record = dict(hashes=source_hashes(HOME, ["decisions.json", "outcomes.py"]), all=summarize(rows),
                  seed=SEED, paired=vs, primary=vs["pair"]["interval"][0] > 0,
                  stronger=vs["all"]["interval"][0] > 0, first_menu=history,
                  positive=select(profitable), negative=select(lambda s: not profitable(s)),
                  even=select(lambda s: s == TWINS[0]), odd=select(lambda s: s == TWINS[1]),
                  ordinary=select(lambda s: s not in TWINS),
                  by_population={str(p): select(lambda s: s == p) for p in POPULATIONS})
    seal("results.json", encode(record), write)
    print("Criterion", record["primary"], "vs triples", record["stronger"], digest("results.json"))
    return record

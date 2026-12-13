"""Rebuild every true-map account with literal endpoints and integer products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from collections import Counter
from functools import cache
from hashlib import sha256

from sensor import (ARMS, BLOCK, EDGES, HOME, NO, READINGS, check, encode, observe, packets,
                    panel, read, seal, source_hashes, universe)
import collect
from fresh import CHANNELS, streams
import reserve

LOCKS = {
    "summary.json": "265c470bb2df9e699bfbb9cfe34531f67de5ac8e68e9321c19d943d024abdffb",
    "heldout.json": "3d04705dee580754a526160c92bf2ff63525d8faa7a1ca18daa12e1fabd39bd1",
}

# Independent of the 330-pattern payout array and logarithm helper.
@cache
def floor_log(a, b):
    n, d = pow(a, 4096), pow(b, 4096)
    exp = n.bit_length()-d.bit_length()
    return exp-int(n << max(-exp, 0) < d << max(exp, 0))


@cache
def endpoints(d):
    return tuple(frozenset(EDGES[e]) for e in universe()[0][d].tolist())


def literal(items, d, proposals, anonymous):
    # Compare threshold times for rounded products, exact products,
    # and five explicitly separate starts. No running minimum here.
    orig = endpoints(d)
    accounts, exits, exact = [], [NO, NO], [NO, NO]
    widths = []
    observed = set()
    for j, (best, high, expected) in enumerate(proposals):
        fresh = [0, 0, 0, 0]
        unseen = set(range(11))-observed
        if j:
            accounts.append([0, 1, 1])
            p = endpoints(best)
        else:
            check(best is None, "Nonuniform opening")
        for t in range(BLOCK*j, BLOCK*(j+1)):
            u, z, v = items[t]
            observed.add(z)
            if not j or (anonymous and z in unseen):
                fresh[3] += 1
                continue
            q = {}
            for w in READINGS[u]:
                close = not p[u].isdisjoint(p[w])
                q[w] = (15 if close else 1) if z in high else (1 if close else 9)
            check(sum(q.values()) == 67, "Prediction norm")
            fresh[(1, 15, 9).index(q[v])] += 1
            truth_hit = orig[u].isdisjoint(orig[v])
            peers = [w for w in READINGS[u] if orig[u].isdisjoint(orig[w]) == truth_hit]
            check(len(peers) in (4, 7) and v in peers, "Wrong partition")
            a, b = len(peers)*q[v], sum(q[w] for w in peers)
            floor = floor_log(a, b)
            for k, bank in enumerate(accounts):
                bank[0] += floor
                bank[1] *= a
                bank[2] *= b
                for rule, level in ((0, 100), (1, 500)):
                    if rule == 0 and k:
                        continue
                    if bank[1] >= level*bank[2]:
                        exact[rule] = min(exact[rule], t+1)
                    if bank[0] > floor_log(level, 1):
                        check(bank[1] >= level*bank[2], "Rounded crossing ahead of exact")
                        exits[rule] = min(exits[rule], t+1)
        check(expected == fresh, "Wrong prequential loss")
        widths.append(fresh)
    return exits, exact


def run(write=False):
    check(source_hashes(HOME, LOCKS) == LOCKS, "Trial data changed")
    hashes, count = sha256(), Counter()
    for i, r in enumerate(collect.records()):
        tape, receipt, offset = panel(i)
        check(receipt == r["receipt"], "Unexpected tape")
        for arm in ARMS:
            book = []
            for x in r[arm]["log"][1:]:
                z, d = x["predictor"] or (0, None)
                book.append((d, [(z+j) % 11 for j in range(4)],
                             x["counts_1_15_9"]+[0 if d is not None else BLOCK]))
            y, exact = literal(observe(tape, arm), packets()[i]["truth"], book, False)
            check(y[0] == r[arm]["true_exit"], "Original path")
            count["original"] += 1
            count["different"] += int(y[0] != exact[0])
            hashes.update(encode([i, arm, y[0], exact[0]]))
    rows = read("fresh.json")["cases"]
    for i, r in enumerate(reserve.records()):
        items, meta = streams(i, rows[i])
        check(all(meta[k] == r[k] for k in meta), "Different held-out tape")
        for k in CHANNELS:
            book = [x[:3] for x in r[k]["books"]]
            y, exact = literal(items[k], rows[i]["truth"], book, k == "unordered")
            check(y == [r[k][a]["true_exit"] for a in ("first", "reserve")], "New path")
            count["heldout"] += 2
            count["different"] += sum(a != b for a, b in zip(y, exact))
            hashes.update(encode([i, k, y, exact]))
    rec = dict(hashes=source_hashes(HOME, [*LOCKS, "audit_accounts.py"]),
               counts=dict(count), digest=hashes.hexdigest(),
               levels=[floor_log(k, 1)+1 for k in (100, 500)])
    seal("audit.json", rec, write)
    print("Exact true-map rechecks", dict(count), flush=True)
    return rec

"""Recompute all true-map crossing times and independently trace the erroneous dictionary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from collections import Counter
from hashlib import sha256

import numpy as np

from untagged import (ARMS, EDGES, HOME, LIMIT, N, NO, READINGS, TRAIN, check, encode,
                      packets, scenario, seal, source_hashes, universe)
from audit_accounts import endpoints, floor_log
from measure import records

LOCK = {
    "comparison.json": "f7bd75adaa53af34342b102e17d94803609ed68178f8fec3edc58058aabbe6c7",
    "observations.jsonl": "671fa034895dd8b842e109979d684222ee4437aa0ecc040d4a9ce29091cf4e02",
}
CUT = floor_log(100, 1)+1


def forecasts(stream, fit):
    chart = endpoints(fit["chart"])
    word = fit["word"]
    for t, (u, v) in enumerate(stream[TRAIN:], TRAIN):
        near, far = (15, 1) if word[t % len(word)] else (1, 9)
        q = {w: far if chart[u].isdisjoint(chart[w]) else near for w in READINGS[u]}
        check(sum(q.values()) == 67, "Lost mass")
        yield t+1, u, v, q


def literal(stream, truth, r):
    chart = endpoints(truth)
    earned = 0
    num, den = 1, 1
    exact = rounded = NO
    scores = Counter()
    for t, u, v, q in forecasts(stream, r["fit"]):
        far = chart[u].isdisjoint(chart[v])
        group = [w for w in q if chart[u].isdisjoint(chart[w]) == far]
        check(len(group) == (7 if far else 4), "Wrong peers")
        a, b = len(group)*q[v], sum(q[w] for w in group)
        scores[q[v]] += 1
        earned += floor_log(a, b)
        num *= a
        den *= b
        if num >= 100*den:
            exact = min(exact, t)
        if earned >= CUT:
            check(num >= 100*den, "Premature exclusion")
            rounded = min(rounded, t)
    check([scores[v] for v in (1, 15, 9)] == r["scores_1_15_9"], "Wrong forecast")
    check(rounded == r["true_exit"], "Wrong exit")
    return rounded, exact


def trace(stream, row, r):
    # No 330-pattern index, lookup of precomputed wagers, packed
    # vote masks, or shared poll routine. Remove rejected maps directly.
    names, corners = universe()
    graph = np.asarray([[i != j and bool(set(x) & set(y)) for j, y in enumerate(EDGES)]
                        for i, x in enumerate(EDGES)], dtype=bool)
    hits = graph[names[:, :, None], names[:, None, :]]
    scores = np.zeros(N, dtype=np.int64)
    keep = np.arange(N)
    exits = np.full(N, NO, dtype=np.uint8)
    e = names[:, row["offer"]]
    buys = (np.asarray(row["menus"])[corners] >> e) & 1
    once, twice = (np.asarray(row[k])[e] for k in ("once", "twice"))
    events, witnesses = {}, {}
    check(buys.min() != buys.max() and once.min() != once.max(), "Immediate answer")
    for t, u, v, q in forecasts(stream, r["fit"]):
        adj = hits[keep, u]
        local = adj[:, v]
        num = np.where(local, 4, 7)*q[v]
        weights = np.array([q.get(w, 0) for w in range(12)], dtype=np.int32)
        den = (adj == local[:, None]) @ weights
        codes = num*100+den
        grid = np.zeros(10600, dtype=np.int64)
        for code in set(codes.tolist()):
            grid[code] = floor_log(*divmod(code, 100))
        scores[keep] += grid[codes]
        past = scores[keep] >= CUT
        exits[keep[past]] = t
        keep = keep[~past]
        check(len(keep), "Empty trace")
        j = int(keep[0])
        if "move" not in events and (buys[keep] == buys[j]).all():
            events["move"] = [t, bool(buys[j]), len(keep)]
        if "forecast" not in events and (once[keep] == once[j]).all() and (twice[keep] == twice[j]).all():
            events["forecast"] = [t, int(once[j]), int(twice[j]), len(keep)]
        if len(keep) == 1:
            events.setdefault("map", [t, j])
        if any(val[0] == t for val in events.values()) or t in (171, 172):
            witnesses[str(t)] = dict(alive=keep.tolist(), true_balance=int(scores[row["truth"]]))
    check(events == r["releases"] and sha256(exits.tobytes()).hexdigest() == r["eliminations"],
          "Failure trace mismatch")
    idx = [row["truth"], events["map"][1]]
    check(events["move"][1] == (row["margin"] >= 0) and idx[0] != idx[1], "Failure labels")
    return dict(indices=idx, images=names[idx].tolist(), offered_edges=e[idx].tolist(),
                steps=witnesses, decisions=events)


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Changed panel")
    hashed, count = sha256(), Counter()
    errors, late_moves, differences = [], Counter(), []
    for i, (row, rec) in enumerate(zip(packets(), records(), strict=True)):
        paid, hidden, receipt = scenario(i, row["truth"])
        check(receipt == rec["receipt"] and receipt["before"] == receipt["after"], "Tape")
        for arm, stream in paid.items():
            r = rec[arm]
            check(sha256(encode(stream)).hexdigest() == r["observations"], "Trail")
            rounded, exact = literal(stream, row["truth"], r)
            if rounded != exact:
                differences.append([i, arm, rounded, exact])
            if r["wrong"]:
                errors.append(dict(case=i, arm=arm, detail=trace(stream, row, r)))
            if arm in hidden and r["releases"].get("move", [0])[0] and not r["right_word"]:
                late_moves[arm] += int("move" not in r["wrong"])
            count[arm] += 1
            hashed.update(encode([i, arm, rounded, exact]))
    check(count == Counter({k: 240 for k in ARMS}), "Missing stream")
    out = dict(hashes=source_hashes(HOME, [*LOCK, "audit_hidden.py"]), counts=dict(count),
               cutoff=CUT, different=differences, digest=hashed.hexdigest(), errors=errors,
               disputed_correct_with_imperfect_clock=dict(late_moves))
    seal("audit.json", out, write)
    print("Direct account checks", sum(count.values()), "differences", differences,
          "wrong runs", len(errors), flush=True)
    return out

"""Audit the follow-up with row intersections and a full depth-first search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from collections import Counter
from functools import cache, reduce
from operator import and_

from audit_memory import column, labels, lines, local
from audit_states import ALL, KERNELS, history
from tapes import HOME, blocks, check_file, encode, read, require, source_hashes


def matching(past, w):
    survivors = ALL
    for t, failures in enumerate(reversed(past)):
        survivors &= failures if w >> t & 1 else ALL ^ failures
    return survivors


def wins(past, stages, needed, d=0):
    if d == 4:
        return 0
    count = 0
    for bad in stages[d][2]:
        after = past[1:]+[bad]
        if matching(after, needed):
            count += 16**(3-d)
        else:
            count += wins(after, stages, needed, d+1)
    return count


@cache
def free(seen, k):
    yes, no = set(), set()
    for w in seen:
        if w & k:
            no.add(w)
        else:
            yes.add(w)
    return frozenset(w for w in range(1024) if not any(w | v == v for v in yes)
                     and not any(w | v == w for v in no))


def rank(past, holes, left, col):
    order = []
    for d in range(left):
        scores = []
        for failures in (col, ALL ^ col):
            short = (past+[failures])[1+d:]
            scores.append(sum(bool(matching(short, w >> d)) for w in holes))
        order.append((sum(scores), min(scores)))
    return order


def stages(s, rows):
    names = labels(s, 1)
    panels = []
    for r in rows[92:96]:
        sites, flips = local(s, r["i"], 1)
        columns = [column(r, j, names) ^ (ALL*(flips >> i & 1)) for i, j in enumerate(sites)]
        answers = [(r["truth"][1] >> j ^ flips >> i) & 1 for i, j in enumerate(sites)]
        bad = [x ^ (ALL*y) for x, y in zip(columns, answers, strict=True)]
        panels.append((columns, answers, bad))
    return panels


def members(past, k):
    return reduce(and_, (ALL ^ f for i, f in enumerate(reversed(past)) if k >> i & 1), ALL)


def case(trace, k, panels, result, method, stats):
    past = trace[-10:]
    seen = frozenset(w for i in range(51) for w in history(trace[i:i+10]))
    gaps = free(seen, k)
    require(sorted(gaps) == result["start"], "Wrong initial uncertainty")
    for i, step in enumerate(result["path"]):
        require(bool(gaps), "Bought after identification")
        cols, answers, bad = panels[i]
        if method == "seek":
            scores = [rank(past, gaps, 4-i, col) for col in cols]
            top = max(scores)
            n = scores.count(top)
            stats.update(dict(seek_purchases=1, all_tied=int(n == 16), unique=int(n == 1),
                              informative_now=int(top[0][0] > 0), can_still_hit=int(any(x for x, y in top))))
            j = scores.index(top)
        else:
            mask = members(past, k)
            j = max(range(16), key=lambda a: min((mask & cols[a]).bit_count(), (mask & ~cols[a]).bit_count()))
            stats["split_purchases"] += 1
        past = past[1:]+[bad[j]]
        seen = seen.union(history(past))
        gaps = free(seen, k)
        require(step == dict(site=j, answer=answers[j], pool=members(past, k), gaps=sorted(gaps)),
                "Repair trace mismatch")
    require(result["solved"] == (not gaps) and (not gaps or len(result["path"]) == 4), "Stopped early")


def audit(write=False):
    stats, outcomes = Counter(), list(lines("repair"))
    controls = read("audit.json")["missing_boundaries"]
    require([(m["stream"], m["kernel"], m["missing"]) for m in controls] ==
            [(o["s"], o["kernel"], [o["boundary"]]) for o in outcomes], "Skipped refusal")
    for (s, rows), entry in zip(blocks(), lines("calibration"), strict=True):
        trials = [r for r in outcomes if r["s"] == s]
        if not trials:
            continue
        panels = stages(s, rows)
        trace = entry["data"][1]["purchases"]
        for r in trials:
            for method in ("seek", "split"):
                case(trace, r["kernel"], panels, r[method], method, stats)
            require(wins(trace[-10:], panels, r["boundary"]) == r["winning_sequences"], "Oracle count")
            stats["seek_only"] += int(r["seek"]["solved"] and not r["split"]["solved"])
            stats["split_only"] += int(r["split"]["solved"] and not r["seek"]["solved"])
    hashes = source_hashes(HOME, ["repair.json", "audit_repair.py"])
    check_file("repair_audit.json", encode(dict(hashes=hashes, counts=stats)), write)
    print("Follow-up audit", stats)

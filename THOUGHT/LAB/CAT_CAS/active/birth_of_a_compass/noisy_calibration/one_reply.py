"""Find two answers to one probe that settle different questions.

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

import numpy as np

from family_maps import (ADJ, ALL, HOME, N, agreements, basis, check, digest, packed, read,
                         recount, seal, source_hashes, step, unanimous, universe, unpacked)
from certificates import LENGTH, WIDTH, codes, facts, select, support_counts
from handshake import forecast_masks, images, recenter, votes
from interrogate import trace

PLAN = {
    "SEPARATION.md": "7e36a68c9a256ec6c38940078f5026e10d48678493a9469295650e300bd8edcf",
    "trials.json": "9bb04ae02bb66bb4ded699671267a28d1f9f0f8c59715300bbb19e35a9b83b50",
}


def base():
    rows = read("packets.json")["cases"]
    runs = read("trials.json")["runs"]
    i = max((i for i in range(10, len(rows)) if rows[i]["margin"] and runs[i]["action"]["move"]),
            key=lambda j: runs[j]["action"]["maps"])
    row = rows[i]
    check(i == 191 and row["offer"] == 0, "Different exploratory case")
    check(trace(runs[i]["action"])[1:3] == [(10, 0)]*2, "Different live witness")
    return row


def match(row):
    # All witnesses here are clean facts in the identity chart. The
    # receiver still allows one bad answer at an unknown time.
    pairs = facts(0)
    code = codes(pairs)
    contrary = votes(row["menus"], 0)
    group = next(g for g in forecast_masks(row) if g & 1)
    check(contrary & 1 == 0 and group == images(0)[0], "Reference judgment")
    clean, robust = support_counts(code)
    moves = support_counts(code[unpacked(contrary)])[1]
    different = support_counts(code[unpacked(ALL ^ group)])[1]
    ok = Counter()
    best = None
    for k in np.flatnonzero((moves > 0) & (different == 0)):
        b = int(k)
        for i in range(WIDTH):
            if not b >> i & 1:
                continue
            for j in range(WIDTH):
                if b >> j & 1 or not set(pairs[i]).intersection(pairs[j]):
                    continue
                a = b ^ (1 << i) ^ (1 << j)
                n = int(robust[a])
                if moves[a] or not different[a] or n != robust[b] or clean[a] != clean[b]:
                    continue
                ok[b.bit_count()] += 1
                uneven = abs(n-2*int(moves[b]))+abs(n-2*int(different[a]))
                rank = uneven, b.bit_count(), -n, a, b
                if best is None or rank < best:
                    best = rank
    check(best and best[0] == 0, "No balanced separation")
    a, b = best[-2:]
    shared = select(a & b, pairs)
    u, v = (set(select(m ^ (a & b), pairs)[0]) for m in (a, b))
    probe, = u & v
    responses = [next(iter(s-{probe})) for s in (u, v)]
    return dict(shared=shared, probe=probe, responses=responses, rank=best,
                matched_by_length={str(k): v for k, v in sorted(ok.items())}, subsets=LENGTH)


def judge(pairs):
    zero = one = ALL
    for i, j in pairs:
        zero, one = step(zero, one, agreements()[i][j])
    check((zero, one) == recount(pairs), "Direct filter disagreement")
    return zero, one


def outcomes(row, pairs):
    table, corners = universe()
    zero, one = judge(pairs)
    check(zero & 1 and one & 1, "Infeasible truth")
    buy = votes(row["menus"], 0)
    result = {}
    for index in np.flatnonzero(unpacked(one)).tolist():
        c, e = int(corners[index]), int(table[index, 0])
        key = (c, e)
        if key not in result:
            result[key] = dict(corner=c, edge=e, maps=[], clean=0, once=row["once"][e],
                               twice=row["twice"][e], buy=bool(buy >> index & 1))
        result[key]["maps"].append(index)
        result[key]["clean"] += int(zero >> index & 1)
    return dict(groups=list(result.values()), maps=one.bit_count(), exact=zero.bit_count(),
                buy=(buy & one).bit_count(), answer=unanimous(one, buy),
                forecasts=sum(bool(g & one) for g in forecast_masks(row)))


def witness(row, data):
    shared = data["shared"]
    paths = [shared+[(data["probe"], v)] for v in data["responses"]]
    a, b = (outcomes(row, p) for p in paths)
    common = outcomes(row, shared)
    check(common["answer"] is None and common["forecasts"] > 1, "Already decided")
    check(a["maps"] == b["maps"] == 16 and a["exact"] == b["exact"] == 4, "Unmatched")
    check((a["answer"], a["forecasts"]) == (False, 2), "Unsettled action")
    check((b["answer"], b["forecasts"]) == (None, 1) and b["buy"] == 8, "Unsettled forecast")
    check([len(t["maps"]) for t in a["groups"]] == [8, 8], "Different split")
    check({t["edge"] for t in b["groups"]} == {0}, "Different offered edges")
    return dict(before=common, action=a, forecast=b)


def boundary(row):
    # If two errors are allowed, a true buy chart can yield both
    # disjoint replies. A one-fault filter would issue a false wait.
    pair = (10, 0)
    buy = votes(row["menus"], 0)
    check(0 < buy.bit_count() < N and judge([pair])[1] == ALL, "Early certification")
    zero, one = judge([pair, pair])
    check(one == zero and unanimous(one, buy) is False, "Ambiguity")
    index = 30240
    table, corners = universe()
    c, e = int(corners[index]), int(table[index, 0])
    check((c, e) == (1, 0) and not ADJ[table[index, 10], e] and (buy >> index) & 1,
          "Two-fault witness")
    return dict(pair=pair, before_buy=buy.bit_count(), after_two=one.bit_count(),
                forecast_classes=sum(bool(g & one) for g in forecast_masks(row)),
                excluded_true_index=index, corner=c, edge=e, excluded_map=table[index].tolist())


def prices(row, c, e):
    order = recenter(c)[1]
    value = basis.prices(tuple(order[i] for i in row["prefix"]), order[e])
    check(value["take"] != value["wait"] and
          (value["take"] > value["wait"]) == bool(row["menus"][c] >> e & 1), "Need strict prices")
    return dict(corner=c, edge=e, **value)


def run(write=False, deep=False):
    check(source_hashes(HOME, PLAN) == PLAN and (deep or not write), "Follow-up inputs")
    row = base()
    selected = match(row)
    results = witness(row, selected)
    keys = sorted({(g["corner"], g["edge"]) for k in ("action", "forecast")
                   for g in results[k]["groups"]})
    check(keys == [(0, 0), (1, 0), (3, 3)], "Different alternatives")
    costs = ([prices(row, c, e) for c, e in keys] if deep else read("separation.json")["prices"])
    rec = dict(hashes=source_hashes(HOME, [*PLAN, "one_reply.py"]), selected=selected,
               outcomes=results, prices=costs, boundary=boundary(row),
               prefix=row["prefix"], offer=0, packet=row["packet"], denominator=12*row["mass"],
               repeat_denominator=144*row["mass"])
    seal("separation.json", rec, write)
    print("Matched paths", selected["probe"], selected["responses"], selected["rank"], flush=True)
    return rec

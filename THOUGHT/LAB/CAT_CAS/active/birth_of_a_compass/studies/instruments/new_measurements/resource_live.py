#!/usr/bin/env python3
"""Paid interventions on a hidden partition of finite supplies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_replay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic retrospective replay only, no optimization
"""

from collections import Counter
from random import Random

import experiment as e
import invent as I
import rig

A = range(8)
TTL = 512


def infer(snap, spend, challenge_seed):
    """Learner receives only signals and a public intervention schedule."""
    for m in range(2, 12):
        obs = snap(m)
        if I.DARK not in obs:
            break
    else:
        return None
    links = [set() for _ in A]
    rs = [None] * 8
    for j in A:
        seq = []
        for a in range(m):
            y = snap(m)
            seq.append(y)
            spend(j, 1, "send")
        for p in A:
            hits = [t for t in range(m) if seq[t][p] == I.MATCH]
            if len(hits) == 1:
                links[p].add(j)
            if p == j and len(hits) == 1:
                rs[p] = hits[0]
    if any(j not in links[j] for j in A):
        return None
    assert all(links[j] == links[k] for j in A for k in links[j])
    misses = 0
    pred = rs.copy()
    tr = Random(challenge_seed)
    for t in range(12):
        for j in A:
            typ = ["send", "life", "pulse"][t % 3]
            n = tr.randrange(1, 6) * (4 if typ == "pulse" else 1)
            spend(j, n, typ)
            for k in links[j]:
                pred[k] = (pred[k] - n) % m
        y = snap(m)
        for j in A:
            misses += (pred[j] == 0) != (y[j] == I.MATCH)
    return m, links, pred, misses


def reconstruct(found, job, public, mult):
    """Infer capacities from posted charges and job acceptance alone."""

    def drain(j):
        k = mult
        while job(j, k):
            k *= 2
        while k > mult:
            k //= 2
            job(j, k)

    unseen = set(A)
    groups = []
    while unseen:
        j = min(unseen)
        drain(j)
        if found:
            group = found[1][j]
            rest = found[2][j]
        else:
            group = {j} | {k for k in sorted(unseen - {j}) if not job(k, 1)}
            rest = 0
        budget = sum(public[k] for k in group) + rest
        groups.append((group, budget))
        unseen -= group
    return groups


def lab(i, row, mode, extra):
    rng = Random((113311 if extra else 317017) + i)
    if extra:
        g = [0] * 8 if i < 16 else [0] * 5 + [1] * 3
    else:
        g = [0, 0, 1, 1, 2, 2, 3, 3] if i % 2 == 0 else [0, 0, 0, 1, 1, 2, 2, 2]
    rng.shuffle(g)
    if i % 5 == 0:
        g = list(range(8))
    B = [
        rng.randrange(9_000_000 if extra else 4_000_000, 12_000_000)
        for _ in range(max(g) + 1)
    ]
    if mode == "twin":
        B[0] += e.SATURATED
    seed = (57401 if extra else 6611) + i * 2
    bank = rig.instrument_bank(11, [Random(seed), Random(seed + 1)])
    stats = Counter()
    R = B.copy()
    public = [0] * 8
    bill = [0] * 8
    log = []
    cost = Counter()

    def charge(j, n, col):
        assert n >= 0 and R[g[j]] >= n
        R[g[j]] -= n
        bill[j] += n
        cost[col] += n

    def snap(m):
        start = B if mode == "silent" else R.copy()
        out = []
        for j in A:
            # simultaneous pre-debit observation, then settle fixed tariff
            r = rig.purchase((m,), row, start[g[j]], bank[m])
            out.append(r.signal)
            price = 4 * (2 * (4 * m * m - m + 1) + 2) + 14 + 1 + 32
            price += (-price) % m
            charge(j, 4 * r.pulses, "pulse")
            charge(j, 14, "send")
            charge(j, 1, "life")
            charge(j, 32, "control")
            charge(j, price - 47 - 4 * r.pulses, "pad")
            public[j] += price
            cost["bits"] += r.bits
            cost["buys"] += 1
        log.append(tuple(out))
        return out

    def spend(j, n, k):
        charge(j, n, k)
        public[j] += n

    def finish(found):
        # prepaid one slot per possible job. eight observers reserve life, 7 broadcast bits, 32 controller credits per slot
        mult = found[0] if found else 1
        for j in A:
            charge(j, TTL, "life")
            charge(j, 7 * TTL, "send")
            charge(j, 32 * TTL, "control")
            charge(j, (-40 * TTL) % mult, "pad")
            public[j] += 40 * TTL + (-40 * TTL) % mult
        t = 0

        def job(j, n):
            nonlocal t
            t += 1
            assert t <= TTL
            ok = n <= R[g[j]]
            if ok:
                charge(j, n, "work")
                public[j] += n
            else:
                cost["refused"] += 1
            return ok

        groups = reconstruct(found, job, public, mult)
        stats["slots"] += t
        stats["maxslots"] = max(stats["maxslots"], t)
        stats["maxbits"] = max(stats["maxbits"], max(public).bit_length())
        stats["sufficient"] += sum(
            x >= len([k for k in A if g[k] == j]) for j, x in enumerate(R)
        )
        return groups

    found = None if mode == "direct" else infer(snap, spend, 44100 + i)
    if found:
        stats["pred"] = 12 * len(A)
        stats["miss"] = found[3]
    elif mode != "direct":
        stats["abstain"] = 1
    if found:
        stats["group"] += all(found[1][j] == {k for k in A if g[j] == g[k]} for j in A)
    if mode in ("drain", "direct"):
        assert found or mode == "direct"
        groups = finish(found)
        stats["exact"] += all(
            {j for j in A if g[j] == g[min(G)]} == G and b == B[g[min(G)]]
            for G, b in groups
        )
        assert all(r < (found[0] if found else 1) for r in R)
        # after prepaid period, no indefinite survival
    stats["pool"] += len(B)
    stats["remain"] += sum(R)
    stats["supply"] += sum(B)
    assert public == bill
    assert sum(B) - sum(R) == sum(
        cost[k] for k in ["pulse", "send", "control", "life", "pad", "work"]
    )
    stats["charged"] = sum(bill)
    return log, stats + cost


def run():
    result = {}
    for extra in (False, True):
        totals = {
            mode: Counter() for mode in ("live", "silent", "twin", "drain", "direct")
        }
        for i, (_, _, row, _) in enumerate(e.populations()):
            logs = {}
            for mode, t in totals.items():
                logs[mode], counts = lab(i, row, mode, extra)
                for k, v in counts.items():
                    if k.startswith("max"):
                        t[k] = max(t[k], v)
                    else:
                        t[k] += v
            assert logs["live"] == logs["twin"] == logs["drain"]
        result["second" if extra else "first"] = totals
    return result

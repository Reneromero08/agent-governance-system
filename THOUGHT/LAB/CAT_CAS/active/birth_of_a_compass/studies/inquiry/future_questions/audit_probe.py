"""Verify the fresh preparations, imagined futures, equivalence classes and scores independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import defaultdict
from fractions import Fraction
from math import isclose
import json

import numpy as np

from branching import HOME, encode, read, require, seal, source_hashes
from independent_future import (ALL, Archive, BASE, START, advance, check_panel, independent_x,
                                old_schedule, prepare, revise, start, compatible, rivals_at)
from future_bank import blocks
from bank import model


def numbered(values):
    return sum(1 << h for h in values)


def dream_frames():
    from inspect_trust import draw
    out = []
    for record in map(json.loads, (HOME/"train_paid.jsonl").read_bytes().splitlines()):
        for i in (18, 40, 62, 84):
            pair = []
            for step in (i, i+1):
                _, public, words, _, _ = draw(record["s"], step)
                panel, q = record["public"][step]
                require(panel == public, "Missing past board")
                pair.append([sum(1 << k for k, w in enumerate(words) if w >> ((q+j)%16) & 1)
                             for j in range(16)])
            out.append(pair)
    return out


def continue_dream(pool, rivals, ordered, b):
    n = pool.bit_count()
    mask = max(ordered, key=lambda col: (pool & col).bit_count()*(n-(pool & col).bit_count()))
    keep = mask if mask & b else ~mask
    return rivals & keep, keep


def all_dreams(templates, b, count, first, after, two, full):
    # No dependence on the proposal implementation. Maximize separated
    # unordered pairs directly in cyclic order on regenerated public boards.
    total, retained = 0, 0
    if first:
        for u, v in templates:
            r, change = continue_dream(after, first, u, b)
            z, change0 = continue_dream(full, first, u, b)
            if count == 3:
                if r:
                    r = continue_dream(two & change, r, v, b)[0]
                if z:
                    z = continue_dream(full & change0, z, v, b)[0]
            total += r.bit_count()
            retained += z.bit_count()
    return total, retained


def inspect(plan, state, ref, board, template, weights, truth):
    b = state[2].rule
    pos, d = plan["i"], plan["d"]
    words, cols, q = board[pos]
    live, _, features, _ = prepare(state, words, cols, ref, q)
    history = state[3]
    old = ALL.intersection(*history)
    pool = old-{b}
    require((b, q, numbered(pool)) == (plan["b"], plan["q"], plan["rivals"]), "Hidden access")
    x = independent_x(live, cols, pool, b, ref)
    theta = weights[str(d)]["numerators"]
    frozen = [sum(a*u for a, u in zip(vals, theta, strict=True)) for vals in x]
    groups = defaultdict(list)
    counts, volumes, sim, pinned, aliases = [], [], [], [], []
    for j, col in enumerate(cols):
        agree = col if b in col else ALL-col
        chosen = pool & agree
        groups[numbered(chosen)].append(j)
        counts.append(len(chosen))
        after = agree.intersection(*history[1:])
        volumes.append(len(after))
        raw, constant = all_dreams(template, 1 << b, d, numbered(chosen), numbered(after),
                                   numbered(agree.intersection(*history[2:])), numbered(agree & old))
        sim.append(raw)
        pinned.append(constant)
        real = [(a, c, r, None) for a, c, r in board[pos:pos+d]]
        aliases.append(rivals_at(real, j, history, pool, b, plan["t"]-d, d))
    require((sim, pinned, counts, volumes) ==
            (plan["forecast"], plan["retained"], plan["immediate"], plan["sizes"]), "Different dreams")
    require(aliases == truth["final"], "Rival outcome mismatch")
    def best(values, eligible):
        order = [k%16 for k in range(q, q+16) if k%16 in eligible]
        return min(order, key=values.__getitem__)
    mismatch = []
    sums = []
    for mask, members in groups.items():
        if len(members) < 2 or not mask:
            continue
        expected = [best(values, members) for values in ([0]*16, frozen, volumes, sim, pinned)]
        mismatch.append([mask, members, expected])
        sums.append([Fraction(aliases[j].bit_count(), mask.bit_count()) for j in expected])
    require(mismatch == plan["ties"], "Different partition")
    geometric = tuple(zip(counts, volumes, strict=True))
    open_sites = [features[-2], features[-1]]+[best(v, range(16)) for v in (frozen, geometric, sim)]
    require(plan["open"] == open_sites, "Open policy mismatch")
    free = [Fraction(aliases[k].bit_count(), len(pool) or 1) for k in open_sites]
    tied = [sum(a[i] for a in sums)/len(sums) if sums else Fraction() for i in range(5)]
    return dict(tied=tied, free=free, t=plan["t"], d=d)


def run_stream(s, raw, entry, template, weights, answers):
    a, b = old_schedule(s)[:2]
    gap = 16+int(np.random.default_rng(2900000000+s).integers(22, 29, 2)[0])
    board = [(*check_panel(row, s, i, a, b), row["q"]) for i, row in enumerate(raw)]
    log = entry["preparation"]
    warm = START
    for i in range(16):
        words, cols, q = board[i]
        y = int(a in cols[q])
        require(log[i] == [raw[i]["public"], q, y], "Warmup drift")
        warm = revise(warm, cols[q], y)
    ref = warm.index(max(warm[:96]))
    state = (start(warm, "partial"), BASE, Archive(), [])
    start_at, findings = None, []
    proposals = iter(entry["choices"])
    for i in range(16, 89):
        words, cols, q = board[i]
        if start_at is None and i>=56 and state[2].hits == 0 and len(state[3]) == 5:
            start_at = i
            require(state[2].rule == b and i<=81, "Eligibility")
        if start_at is not None:
            r = i-start_at
            require(r == state[2].hits, "Run drift")
            for t in (3, 7, 9):
                if t-r in (2, 3):
                    p, out = next(proposals), next(answers)
                    require((i, t, t-r) == (p["i"], p["t"], p["d"]) and
                            (s, t, t-r) == (out["s"], out["t"], out["d"]), "Index mismatch")
                    findings.append(inspect(p, state, ref, board, template, weights, out))
            if r == 7:
                require(len(log) == i and next(proposals, None) is None, "Incomplete preparation")
                break
        y = int(b in cols[q]) if start_at is not None or i<gap else raw[i]["truth"][1] >> q & 1
        require(log[i] == [raw[i]["public"], q, y], "Preparation drift")
        state = advance(state, prepare(state, words, cols, ref, q)[-1], ref, words, cols, q, y)
    require(len(findings) == 6, "Missing checkpoint")
    return findings


def verify_scores(data):
    report = read("probe_results.json")
    draws = np.random.default_rng(4300000000).integers(96, size=(20000, 96))
    for scope, names in (("tied", ["cyclic", "frozen", "fewest", "simulated", "retained"]),
                         ("free", ["challenge", "split", "frozen", "fewest", "simulated"])):
        by = {}
        for index, p in enumerate(names):
            by[p] = [sum(row[scope][index] for row in stream)/6 for stream in data]
            require(float(sum(by[p])/96) == report[scope]["metrics"]["all"][p], "Mean discrepancy")
        for label, check in report[scope]["tests"].items():
            p, q = label.split("_vs_")
            a, b = names.index(p), names.index(q)
            better = sum(sum(c[scope][a]-c[scope][b] for stream in data for c in stream if c["t"]==t)<0
                         for t in (3, 7, 9))
            deltas = [x-y for x, y in zip(by[p], by[q], strict=True)]
            wins, losses = sum(z<0 for z in deltas), sum(z>0 for z in deltas)
            sorted_boot = np.sort(np.array(deltas, dtype=float)[draws].sum(axis=1)/96)
            for k, v in zip((.025, .975), check["interval"], strict=True):
                t = k*19999
                j = int(t)
                expected = sorted_boot[j]*(1+j-t)+sorted_boot[j+1]*(t-j)
                require(isclose(expected, v, abs_tol=1e-15), "Interval drift")
            require((wins, losses, better, float(sum(deltas)/96)) ==
                    (check["wins"], check["losses"], check["better_thresholds"], check["delta"])
                    and check["passed"] == (wins>losses and better>=2 and sum(deltas)<0), "Comparison")


def audit(write=False):
    fit, templates = model(), dream_frames()
    records = map(json.loads, (HOME/"probe_choices.jsonl").read_bytes().splitlines())
    answers = iter(map(json.loads, (HOME/"probe_outcomes.jsonl").read_bytes().splitlines()))
    data = []
    for (s, rows), entry in zip(blocks(), records, strict=True):
        require(s == entry["s"], "Stream mismatch")
        data.append(run_stream(s, rows, entry, templates, fit["targets"]["blind"]["weights"], answers))
        if len(data) % 24 == 0:
            print("Independent lookahead", len(data), flush=True)
    require(next(answers, None) is None and len(data) == 96 and len(templates) == 256, "Count mismatch")
    verify_scores(data)
    info = dict(streams=len(data), menus=sum(map(len, data)), possible_futures=len(templates),
                hashes=source_hashes(HOME, ["probe_results.json", "audit_probe.py", "test_audit.json"]))
    seal(HOME/"probe_audit.json", encode(info), write)
    print("Independent choices, scores and intervals verified")

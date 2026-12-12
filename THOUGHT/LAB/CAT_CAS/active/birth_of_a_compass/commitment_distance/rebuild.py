"""Independently recover posterior margins, candidate sets, choices, training costs and test cells.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_distance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np

from paths import HOME, PRIOR, journal, require
from reconstruct import (ALL, BASE, D, START, T, U, accumulate, after, aligned,
                         check_panel, fraction, old_schedule, revise, start)
from CAT_CAS._lib.compass_recall import Archive

BASES = ("random", "split")
WORLDS = ("return", "shift", "face", "shuffle")
TRAIN = (4, 5, 6, 8)


def rows(path):
    return map(json.loads, path.read_bytes().splitlines())


def prepare(state, words, cols, ref, q):
    post, confidence, slot, samples = state
    before, local = aligned(post, "partial", cols, ref)
    avg, weight = sum(local)//16, fraction(confidence)
    scaled = [x*weight+avg*(U-weight) for x in local]
    live = [x if ref in c else D-x for x, c in zip(scaled, cols, strict=True)]
    if slot.hits < 0:
        n, test, split = -1, q, q
    else:
        survivors = ALL.intersection(*samples)
        n = len(survivors)
        agrees = [len(survivors & (c if slot.rule in c else ALL-c)) for c in cols]
        test = min(range(16), key=lambda j: (agrees[j], (j-q) % 16))
        split = min(range(16), key=lambda j: (abs(n-2*agrees[j]), (j-q) % 16))
    sign = words[slot.rule] if slot.rule >= 0 else -1
    return live, sign, [slot.rule, slot.hits, n, test, split], (before, local, avg)


def advance(state, work, ref, words, cols, j, y):
    _, confidence, slot, samples = state
    before, local, avg = work
    possible = cols[j] if y else ALL-cols[j]
    gain = 16*(avg-local[j])*(avg+local[j]-2*T*int(ref in possible))
    spread = sum(x*x for x in local)-16*avg*avg
    rate = 0 if gain < -4*T*T else 12 if gain < 0 else 16
    confidence = accumulate(confidence, rate, gain, spread)
    post = after("partial", before, cols[j], ref, y)
    if slot.hits >= 0:
        samples = (samples+[possible])[-5:]
    changed = replace(slot)
    changed.observe(post, ref, fraction(confidence), words, j, y)
    return post, confidence, changed, samples


def panels(s, raw, observations, actions, routes):
    a, b, _, _ = old_schedule(s)
    gap, fork = (16+np.random.default_rng(2900000000+s).integers(22, 29, 2).cumsum()).tolist()
    face, = {0, 1, 2}-{a//32, b//32}
    third = face*32+b%32
    warm = START
    for i in range(96):
        row = next(raw)
        words, cols = check_panel(row, s, i, a, b)
        v = next(observations)
        x, q, pairs = v[0], v[1], v[-1]
        require((x, q) == (row["public"], row["q"]), "Different panel")
        truth = [words[b], words[b ^ 2], words[third], row["truth"][1]]
        if i < fork:
            truth = [row["truth"][int(i >= gap)]]*4
        if i < 16:
            y = words[a] >> q & 1
            require(all(pair == [q, y] for pair in pairs), "Bad warmup")
            warm = revise(warm, cols[q], y)
            if i == 15:
                ref = warm.index(max(warm[:96]))
                states = [(start(warm, "partial"), BASE, Archive(), [])]
                branch = [0]*(4*len(routes))
            continue
        forecasts = [prepare(v, words, cols, ref, q) for v in states]
        pending, issued = [], []
        for pos, (fallback, k) in zip(branch, routes*4, strict=True):
            live, sign, entry, _ = forecasts[pos]
            r = entry[1]
            j = entry[3] if k != 11 and r >= k else q if fallback == "random" else entry[4]
            pending.append(entry+[j])
            issued.append((live, sign, entry[0], r, j))
        answers = [[e[-1], truth[z//len(routes)] >> e[-1] & 1] for z, e in enumerate(pending)]
        if actions is not None:
            require(next(actions) == pending and pairs == answers, "Different decisions or answers")
        else:
            require(all(pairs[k*8] == [q, w >> q & 1] for k, w in enumerate(truth)),
                    "Different archived scoring observations")

        yield i, q, issued, truth, dict(s=s, gap=gap, fork=fork, a=a, b=b, third=third)
        successors, branch = list(zip(branch, answers, strict=True)), []
        ids, reached = {}, []
        for old, (j, y) in successors:
            code = old, j, y
            if code not in ids:
                ids[code] = len(reached)
                reached.append(advance(states[old], forecasts[old][-1], ref, words, cols, j, y))
            branch.append(ids[code])
        states = reached


def rebuild_fit(fit):
    raw = rows(PRIOR / "records.jsonl")
    paid = rows(PRIOR / "observations.jsonl")
    routes = [(f, k) for f in BASES for k in range(12)]
    totals = {str(t): [[0, 0] for _ in routes] for t in TRAIN}
    key = sha256()
    for s in range(1700, 1764):
        for i, q, issued, truth, _ in panels(s, raw, paid, None, routes):
            key.update(journal([(j, h, r, live[q], sign) for live, sign, h, r, j in issued]))
            for z, (live, sign, h, r, j) in enumerate(issued):
                world, k = divmod(z, len(routes))
                y = D*(truth[world] >> q & 1)
                for t in TRAIN:
                    pred = live[q] if r < t else D*(sign >> q & 1)
                    cost = (pred-y)**2
                    totals[str(t)][k][0] += cost
                    if r >= t:
                        totals[str(t)][k][1] += cost
    require(next(raw, None) is None and next(paid, None) is None, "Extra training data")
    require(totals == fit["costs"] and key.hexdigest() == fit["commitment"], "Training replay")
    print("Independent training replay", key.hexdigest(), flush=True)
    return key.hexdigest()


def check_cells(stream, trace, routes, menu, digest):
    index = {tuple(r): k for k, r in enumerate(routes)}
    expected = {}
    for threshold, policies in menu.items():
        for base in BASES:
            for k in set(policies.values()):
                expected[int(threshold), base, k] = {w: [0]*7 for w in WORLDS}
    for i, q, batch, truth, spec in trace:
        digest.update(journal([(live, word) for live, word, *_ in batch]))
        age = i-spec["fork"]
        if age < 0:
            continue
        for arm, (world, answer) in enumerate(zip(WORLDS, truth, strict=True)):
            lines = batch[len(routes)*arm:len(routes)*(arm+1)]
            losses = [sum((D-v)**2 if answer & 2**j else v*v for j, v in enumerate(live))
                      for live, *_ in lines]
            for (t, base, k), item in expected.items():
                pos = index[(base if k else "random", k)]
                _, word, stored, hits, site = lines[pos]
                fire = hits >= t
                if arm == 0 and not age:
                    item.update(ready=(stored == spec["b"] and not fire), first=None, prompt=False)
                if arm == 0 and fire and item["first"] is None:
                    item.update(first=age, prompt=item["ready"] and age in range(1, t+1) and word == answer)
                loss = (D**2*sum(((word >> j) & 1) != ((answer >> j) & 1) for j in range(16))
                        if fire else losses[pos])
                fields = (1, int(fire), int(k < 11 and hits >= k), int(hits+1 == t),
                          int(site != lines[index[base, 4]][4]), loss, int(fire)*loss)
                item[world] = [a+b for a, b in zip(item[world], fields, strict=True)]
    check = {f"{t}/{f}/{k}": c for (t, f, k), c in expected.items()}
    require(stream == dict(**spec, cells=check), "Incorrect stream metrics")


def rebuild_test(report, blind):
    routes = blind["routes"]
    raw, paid, actions, scores = [rows(HOME / path) for path in
        ("records.jsonl", "observations.jsonl", "actions.jsonl", "streams.jsonl")]
    digest = sha256()
    for s in range(1900, 1964):
        trace = panels(s, raw, paid, actions, routes)
        check_cells(next(scores), trace, routes, report["menu"], digest)
    require(all(next(it, None) is None for it in (raw, paid, actions, scores)), "Extra test data")
    require(digest.hexdigest() == blind["commitment"], "Unmatched independent forecasts")
    print("Independent test replay", digest.hexdigest(), flush=True)
    return digest.hexdigest()

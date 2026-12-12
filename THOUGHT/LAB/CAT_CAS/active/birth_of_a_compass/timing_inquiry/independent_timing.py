"""Reconstruct every choice with candidate sets, and every forecast with signed margins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
import json

import numpy as np

from timing import HOME
from acquire import require
from reconstruct import ALL, D, START, check_panel, old_schedule, recover, revise

NAMES = ("uniform", "challenge", "split", "switch", "fallback", "wait", "coin", "fitted")
ARMS = ("return", "novel", "third", "shuffle")
WIDTH = len(NAMES)


def lines(name):
    return iter(map(json.loads, (HOME / name).read_bytes().splitlines()))


def testing(name, run, coin):
    if run < 0:
        return False
    if name == "coin":
        return coin
    return (name == "challenge" or (name == "fitted" and run > 2)
            or (name in ("switch", "fallback") and run > 3) or (name == "wait" and run > 4))


def check_choice(entry, cols, q, name, coin, evidence):
    _, h, run = entry[:3]
    if run < 0:
        wanted = [-1, q, q, q]
    else:
        left = ALL.intersection(*evidence[-5:])
        agree = [(c if h in c else ALL-c) & left for c in cols]
        test = min(range(16), key=lambda j: (len(agree[j]), (j-q) % 16))
        split = min(range(16), key=lambda j: (abs(len(left)-2*len(agree[j])), (j-q) % 16))
        default = q if name in ("uniform", "fallback") else split
        site = test if testing(name, run, coin) else default
        wanted = [len(left), test, split, site]
    require(entry[8:] == wanted, "Invalid proposal or timing")


def rebuild(s, stream, raw, paid, actions):
    a, b, _, _ = old_schedule(s)
    ends = np.random.default_rng(2900000000+s).integers(22, 29, size=2).cumsum()
    gap, fork = (16+ends).tolist()
    face, = {0, 1, 2}-{a//32, b//32}
    third = 32*face+b%32
    require([stream[key] for key in ("s", "a", "b", "third", "gap", "fork")] ==
            [s, a, b, third, gap, fork], "Changed targets or switch times")
    history, log, warm = [], [], START
    evidence = [[] for _ in range(4*WIDTH)]
    for i in range(96):
        row = next(raw)
        words, cols = check_panel(row, s, i, a, b)
        x, q, coin, pairs = next(paid)
        expected = int(np.random.default_rng(3400000000+s*1000+i).integers(12440)) < 2299
        require((x, q) == (row["public"], row["q"]) and coin is expected and len(pairs) == 4*WIDTH,
                "Public view or randomization")
        if i >= fork:
            targets = [words[b], words[b ^ 2], words[third], row["truth"][1]]
        else:
            targets = [row["truth"][int(i >= gap)]]*4
        if i >= 16:
            choices = next(actions)
            require(len(choices) == 4*WIDTH and (i > fork or choices[:WIDTH]*4 == choices), "Prefix")
            log.append(choices)
        for k, (j, y) in enumerate(pairs):
            require(y == targets[k//WIDTH] >> j & 1, "Paid bit")
            if i < 16:
                require(j == q, "Bad warmup site")
            else:
                entry = choices[k]
                check_choice(entry, cols, q, NAMES[k % WIDTH], coin, evidence[k])
                require(j == entry[-1], "Wrong payment")
                if entry[2] >= 0:
                    evidence[k].append(cols[j] if y else ALL-cols[j])
        if i < 16:
            warm = revise(warm, cols[q], pairs[0][1])
        history.append((x, words, cols, targets, q, pairs, coin))
    # The earlier independent implementation of the live and dormant trackers
    # uses the selected site and bit. Compare the state before every update.
    traces = []
    for k in range(4*WIDTH):
        panels = [(x, w, c, [t[k//WIDTH]], p[k][0], [p[k][1]]) for x, w, c, t, _, p, _ in history]
        traces.append(recover(warm, panels, 0, fork, [[r[k][:8]] for r in log]))
    return history, log, traces


def check_stream(s, stream, raw, paid, actions, digest):
    panels, log, traces = rebuild(s, stream, raw, paid, actions)
    gap, fork, b = (stream[key] for key in ("gap", "fork", "b"))
    groups = {w: {p: Counter() for p in NAMES} for w in ("gap", "early_return", *ARMS)}
    matched = {w: Counter() for w in ARMS}
    for i in range(16, 96):
        _, words, _, targets, q, pairs, coin = panels[i]
        for k, trace in enumerate(traces):
            state, packet, _, _ = trace[i-16]
            a, parent = packet.splitlines(keepends=True)[:2]
            digest.update(a+parent)
            arm, method = divmod(k, WIDTH)
            if i < gap or (i < fork and arm):
                continue
            target = targets[arm]
            lost = {site for site, _ in pairs[WIDTH*arm:WIDTH*arm+WIDTH]}
            def costs(raw):
                return [(D-v)**2 if target & 2**j else v*v for j, v in enumerate(json.loads(raw))]
            losses = costs(a)
            h, run, top = state[1], state[2], state[4]
            test, split = log[i-16][k][9:11]
            name = NAMES[method]
            using_test = testing(name, run, coin)
            trigger = run >= 5
            at80 = (arm in (1, 2) and i >= fork and
                    top == (b ^ 2 if arm == 1 else stream["third"]))
            fields = dict(n=1, uses=int(trigger), changed=int(pairs[k][0] != q),
                          loss=sum(losses), live=sum(costs(parent)), common=16-len(lost),
                          held=sum(v for j, v in enumerate(losses) if j not in lost),
                          early_uses=int(trigger and fork <= i < fork+5), standby=int(run >= 0),
                          tests=int(using_test), distinct=int(test != split),
                          distinct_tests=int(using_test and test != split), at80=int(at80))
            world = ARMS[arm]
            groups["gap" if i < fork else world][name].update(fields)
            if arm == 0 and fork <= i < fork+10:
                groups["early_return"][name].update(fields)
            if name == "split" and run == 4 and i >= fork:
                bad = target ^ words[h]
                u, v = bad >> test & 1, bad >> split & 1
                matched[world].update(dict(n=1, challenge=u, split=v, only_challenge=int(u > v),
                                           only_split=int(v > u), different=int(test != split)))
    require(groups == stream["scores"] and matched == stream["matched"], "Trace metrics differ")
    for k, name in enumerate(NAMES):
        block = log[fork-16:]
        h, run = block[0][k][1:3]
        first = next((t for t, row in enumerate(block) if row[k][2] > 4), None)
        delays = {w: next((t for t, row in enumerate(block) if row[arm*WIDTH+k][4] == rule), None)
                  for w, arm, rule in (("novel", 1, b ^ 2), ("third", 2, stream["third"]))}
        want = dict(first=first, stored=h, run=run, first80=delays,
                    prompt=h == b and run <= 4 and first in range(1, 6))
        require(stream["events"][name] == want, "Timing or return mismatch")

"""Independently recover the archive, signed margins, eligible rules and exact losses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_recall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from math import lcm
import json

import numpy as np

from acquisition import require
from independent import (BASE, START, T, U, accumulate, after, aligned, check_panel, fraction,
                         old_schedule, revise, start)

D = U*T
L = lcm(D, *range(1, 97))
ALL = frozenset(range(96))
NAMES = ("recall", "parent", "map", "swapped", "always", "three", "seven")
ARMS = ("return", "novel", "shuffle", "alias")


def history(s, rows, observations):
    a, b, _, _ = old_schedule(s)
    cuts = 16+np.random.default_rng(2900000000+s).integers(22, 29, 2).cumsum()
    gap, fork = cuts.tolist()
    warm, panels = START, []
    for i in range(96):
        row = next(rows)
        words, cols = check_panel(row, s, i, a, b)
        x, site, bits = next(observations)
        require((row["public"], row["q"]) == (x, site), "Public access")
        if i < fork:
            faces = [row["truth"][int(i >= gap)]]*4
        else:
            rng = np.random.default_rng(3000000000+1000*s+i)
            eligible = [j for j in range(16) if j != site]
            toggles = set()
            for flag in (False, True):
                pool = [j for j in eligible if (b in cols[j]) == flag]
                toggles.update(map(int, rng.choice(pool, 4, replace=False)))
            altered = sum(2**j for j in range(16) if (b in cols[j]) != (j in toggles))
            faces = [words[b], words[b ^ 2], row["truth"][1], altered]
            require((altered ^ words[b]).bit_count() == 8 and bits[0] == bits[3], "Bad alias")
        require(row["faces"] == faces and bits == [y >> site & 1 for y in faces], "Control answers")
        if i < 16:
            warm = revise(warm, cols[site], bits[0])
        panels.append((x, words, cols, faces, site, bits))
    return a, b, gap, fork, warm, panels


def losses(predicted, uses, answer, omitted, columns, possible):
    counts = Counter(n=1)
    for name, fire in uses.items():
        counts["uses_"+name] = int(fire)
    estimates = {k: ([x*(L//D) for x in p]) for k, p in predicted.items()}
    if possible is not None:
        estimates["fresh"] = ([len(c & possible)*(L//len(possible)) for c in columns]
                              if possible else [L//2]*16)
    for name, p in estimates.items():
        all_sites = unpaid = 0
        for j, y in enumerate(p):
            loss = (L-y if answer >> j & 1 else y)**2
            all_sites += loss
            if j != omitted:
                unpaid += loss
        counts[name], counts["unpaid_"+name] = all_sites, unpaid
    return counts


def recover(warm, panels, hidx, fork, actions):
    ref = warm.index(max(warm[:96]))
    post, state = start(warm, "partial"), BASE
    saved, since = -1, None
    candidates, small, matched = [], [], []
    log = []
    possible = ALL
    for i in range(16, 96):
        x, words, cols, truth, j, paid = panels[i]
        before, local = aligned(post, "partial", cols, ref)
        avg = sum(local)//16
        w = fraction(state)
        def run(h):
            if since is None:
                return -1
            return next((k for k, matches in enumerate(reversed(matched)) if h not in matches),
                        len(matched))
        r, swap = run(saved), run(saved ^ 2)
        z = sum(post)
        top80 = next((k for k in range(96) if 5*post[k] >= 4*z), -1)
        mass, low = -1, False
        if saved >= 0:
            m, rest = divmod(post[saved]*10**9, z)
            mass, low = m+int(2*rest >= z), 5*post[saved] <= z
        public_log = [ref, saved, r, swap, top80, mass, int(low), w]
        require(actions[i-16][hidx] == public_log, f"Independent decision mismatch at {i}")
        def forecast(rate):
            nums = [u*rate+avg*(U-rate) for u in local]
            return [v if ref in c else D-v for c, v in zip(cols, nums, strict=True)]
        parent = forecast(w)
        fires = dict(recall=r > 4, swapped=swap > 4, always=since is not None,
                     three=r > 2, seven=r > 6)
        predicted = dict(parent=parent, map=forecast(U))
        for name, active in fires.items():
            rule = saved ^ (2 if name == "swapped" else 0)
            predicted[name] = [D*int(rule in col) for col in cols] if active else parent
        block = "".join(json.dumps(predicted[k], separators=(",", ":"))+"\n" for k in NAMES)
        loss = losses(predicted, fires, truth[hidx], j, cols, possible if i >= fork else None)
        log.append((public_log, block.encode("ascii"), loss, possible))

        y = paid[hidx]
        support = cols[j] if y else ALL-cols[j]
        if i >= fork:
            possible = possible.intersection(support)
        obs = T*int(ref in support)
        gain = 16*(avg-local[j])*(avg+local[j]-2*obs)
        spread = sum(t*t for t in local)-16*avg*avg
        rate = 0 if gain < -4*T*T else 12 if gain < 0 else 16
        state = accumulate(state, rate, gain, spread)
        post = after("partial", before, cols[j], ref, y)
        z = sum(post)
        if since is not None:
            matched.append(support)
        elif saved < 0:
            candidate = next((k for k in range(96) if k != ref and 10*post[k] >= 9*z), -1)
            candidates.append(candidate)
            if candidate >= 0 and candidates[-3:] == [candidate]*3:
                saved = candidate
        else:
            small.append(5*post[saved] <= z)
            if len(small) >= 3 and all(small[-3:]) and fraction(state) <= U//2:
                since = i
    return log

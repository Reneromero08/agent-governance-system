"""Reconstruct the observer from physical traversals with a separate sensor decoder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from hashlib import sha256
from itertools import product
from math import prod

import numpy as np

from landing_source import BLOCK, TIMES, check
from apparatus import draws, ring, wiring
from motion import KEYS
from detector import Q
from stop_policy import COST, DENOM, HORIZONS, REWARD, TOP, values
from use_landing import choose

CYCLES = [ring(i) for i in range(44)]
LAND = {(i, d): [r[(r.index(i)+d) % 22] for r in CYCLES] for i in range(11) for d in range(3)}
K = [KEYS.index(tuple(sorted(tuple(sorted((a, r[j-1]))) for j, a in enumerate(r)))) for r in CYCLES]


def design():
    rows = {}
    for d, i, j in product(range(3), range(11), range(22)):
        row = tuple(int(x == j) for x in LAND[i, d])
        rows.setdefault(row, (d, i, j))
    return tuple(rows.values()), np.array(list(rows), dtype=np.int64)


QUESTIONS, MATRIX = design()


def collapse(z):
    return [a+b for a, b in ([v for k, v in zip(K, z) if k == g] for g in range(22))]


def series(item, key):
    # Only this verifier looks up the slot. The testing sequence is
    # determined from previous replies in an independently ordered model.
    word, _, noise = draws(item["panel"], item["slot"])
    reports = {r["size"]: r for r in item["records"]}
    raw = sha256()
    w = [1]*44
    for at in range(0, TIMES[-1]+1, BLOCK):
        n = sum(w)
        quantized = [Q*v//n for v in w]
        if at in reports:
            check(reports[at]["path"] == raw.hexdigest(), "Physical path")
            check(reports[at]["prediction"] == collapse(quantized), "Physical forecast")
        yield at, collapse(w), raw.hexdigest()
        if at == TIMES[-1]:
            return
        # Minimize the difference in truncated probability masses.
        delta = MATRIX @ np.asarray(quantized, dtype=np.int64)
        pos = int(np.argmin(abs(sum(quantized)-2*delta)))
        d, i, j = QUESTIONS[pos]
        a = LAND[i, d][key]
        r = slice(at, at+BLOCK)
        levels = np.where(word[[a, j], r], 30, 2)
        y = (noise[:, r] < levels).astype(np.uint8)
        raw.update(bytes((d, i, j))+y.T.tobytes())
        # Multiply reduced likelihood ratios per response, with a
        # common denominator cleared. No primary block factors.
        codes = y[0]+y[1]
        freq = np.bincount(codes, minlength=3).tolist()
        ratios = [prod(u**v for u, v in zip(x, freq)) for x in
                  ((98881, 11161, 1153), (105153, 8025, 2721))]
        w = [v*ratios[t] for v, t in zip(w, MATRIX[pos])]


def trajectory(item):
    key = wiring(item["panel"])[item["slot"]]
    expected = {s["h"]: s for s in item["stops"]}
    used = {}
    paths = {h: [] for h in HORIZONS}
    for at, p, path in series(item, key):
        total = sum(p)
        winner = max(range(22), key=p.__getitem__)
        ordinary = REWARD[winner]
        score = sum(v*r for v, r in zip(ordinary, p))
        cap = at == TIMES[-1]
        if cap:
            fallback = values(choose(item["records"][-1]["prediction"]))
            mixed = sum(v*r for v, r in zip(fallback, p))
        for h in HORIZONS:
            affordable = h*max(0, score)+COST*total >= h*TOP*total
            alt = cap and not affordable
            v = mixed if alt else score
            code = (-2 if alt else winner) if v > 0 else -1
            reward = (fallback if alt else ordinary)[K[key]] if code != -1 else 0
            paths[h].append(h*reward-(at//BLOCK)*COST)
            if h not in used and (affordable or cap):
                record = dict(action=code, size=at, certified=affordable, h=h,
                              expected_floor=max(0, v)*10**12//(DENOM*total), path=path)
                check(expected[h] == record, "Stopping time or posterior")
                used[h] = at//BLOCK
    return key, paths, used

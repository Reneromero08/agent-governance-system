"""Reconstruct training from the journal with signed margins and rational group means.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B review.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
import json
from collections import Counter

import numpy as np

from arena import require
from train import FIT, LOG, frozen
from crosscheck import START, draw, margins, revise, schedule


def refreshed(w):
    t = sum(w)
    return tuple(x*3968+t for x in w[:-1]) + (3968*w[-1]+32*t,)


def rng(s, i):
    r = np.random.default_rng(1700000000+1000*s+i)
    return int(r.integers(65536)), int(r.integers(16))


def evidence(row, j, word):
    z = row["zero"][48+j]
    return 256-z if (word >> j) % 2 else z


def verify_world(row, shadow, s, i, spec, training):
    a, b, first, back = spec
    _, x, rules, loose, r = draw(s, i)
    require((row["s"], row["i"], row["public"]) == (s, i, x), "Wrong view")
    require(len(row["zero"]) == 64 and min(row["zero"]) >= 0 and max(row["zero"]) <= 112,
            "Vote failure")
    cols = [frozenset(k for k, val in enumerate(rules) if val >> j & 1) for j in range(16)]
    if i < 16:
        site = int(np.random.default_rng(1600000000+s*1000+i).integers(16))
    else:
        shadow = refreshed(shadow)
        z, _ = margins(shadow, cols)
        site = min(range(16), key=lambda j: abs(z[j]))
    require(site == row["ref"], "Reference site changed")
    base = rules[a]
    wanted = [base]*(4 if training else 5)
    if i >= first:
        wanted[1] = rules[b] if i < back else base
        wanted[2] = loose
        for arm, size in [(3, 4)] if training else [(3, 4), (4, 1)]:
            while True:
                locations = []
                for bit in (0, 1):
                    pool = [j for j in range(16) if j != site and base >> j & 1 == bit]
                    locations.extend(r.choice(pool, size, replace=False).tolist())
                mask = sum(2**j for j in locations)
                if base ^ mask not in rules:
                    break
            require(mask.bit_count() == size*2 and not mask & (1 << site), "Hidden swaps")
            wanted[arm] = base ^ mask
    require(row["truth"] == wanted, "World mismatch")
    return cols, revise(shadow, cols[site], (base >> site) % 2)


def loss(f, j, y):
    z, d = f
    return Fraction(d+(1-2*y)*z[j], 2*d)**2


def refit():
    model = frozen()
    archive = iter(map(json.loads, LOG.read_bytes().splitlines()))
    samples, levels = [], []
    for s in range(200, 264):
        spec = schedule(s)
        w = shadow = START
        for i in range(96):
            row = next(archive)
            cols, shadow = verify_world(row, shadow, s, i, spec, True)
            truth = row["truth"][s % 4]
            if i < 16:
                j = row["ref"]
                require(row["bought"] == [j, evidence(row, j, truth)], "Warmup")
                w = shadow
                continue
            u, q = rng(s, i)
            audit = int(u < 32768)
            m = refreshed(w)
            prior = margins(m, cols)
            j = q if audit else min(range(16), key=lambda k: abs(prior[0][k]))
            y = truth >> j & 1
            gain = None
            if i > 16 and audit:
                old = margins(refreshed(skipped), cols)
                gain = round(10**9*(loss(old, j, y)-loss(prior, j, y)))
                samples.append((previous, action, gain))
            previous = int(100*Fraction(max(m[:96]), sum(m)))
            levels.append(previous)
            action = audit
            require(row["bought"] == [j, evidence(row, j, truth), previous, action, gain],
                    "Training action or feedback")
            skipped, w = w, revise(m, cols[j], y)
    require(next(archive, None) is None, "Extra observations")
    values, eligible = {}, {}
    for t in [0, 25, 50, 75, 80, 90]:
        groups = [[r for r in samples if (r[0] >= t) == high] for high in (False, True)]
        stats = [[[len(v), sum(v)] for v in ([r[2] for r in g if r[1] == arm] for arm in (0, 1))]
                 for g in groups]
        require(stats == model["bins"][str(t)], "Incorrect support")
        if t and any(n < 100 for cat in stats for n, _ in cat):
            continue
        for low in (0, 1):
            high = low ^ int(t > 0)
            total = 0
            for group, take in zip(groups, [low, high], strict=True):
                if group:
                    v = [r[2] for r in group if r[1] == take]
                    total += len(group)*Fraction(sum(v), len(v))
            values[t, low, high] = total/len(samples)
    for c in model["candidates"]:
        eligible[c["cut"], c["low"], c["high"]] = Fraction(*c["value"])
    require(eligible == values, "Different candidates")
    best = min(values, key=lambda k: (-values[k], k))
    selected = model["chosen"]
    require(best == (selected["cut"], selected["low"], selected["high"]) and
            Fraction(*selected["value"]) == values[best], "Different optimum")
    routed = sum(best[2] if x >= best[0] else best[1] for x in levels)
    require(model["constant"] == int(values[0, 1, 1] > values[0, 0, 0]) and
            (len(samples), len(levels), routed, round(Fraction(65536*routed, len(levels)))) ==
            tuple(model[k] for k in ["scored", "decisions", "routed", "rate"]), "Fit mismatch")
    print("Independent training replay", best, len(samples), "rewards", flush=True)
    return model


if __name__ == "__main__":
    refit()

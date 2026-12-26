"""Check every certification against full, unpooled physical response probabilities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from hashlib import sha256
from math import prod

import numpy as np

from validation_source import check, rows
from audit_clock import clock, orient
from freeze_validation import future
from learner_repair import Q, SCALE, LIMIT
from private_repair import trial_data
from score_validation import G, tag


def decision(z, y, cost, c, scale, test):
    # Independent fixed-point check multiplying entire blocks before
    # rounding. Stop on any ambiguity in the second computation.
    sign = 1 if test > 0 else -1
    unit = 10**35
    lo = hi = unit
    den = (8*scale)**32
    off = 8*(scale-c)-test*cost
    for i in range(0, len(z), 32):
        mult = prod(off+8*sign*y[j] for j in z[i:i+32])
        lo = lo*mult//den
        hi = -((-hi*mult)//den)
        check(hi < 20*unit or lo >= 20*unit, "Unresolved stop")
        if lo >= 20*unit:
            return i+32
    return 0


def rounded(total, n):
    d = (n+64)*SCALE
    return np.sign(total)*np.minimum(Q, (abs(total)*Q+d//2)//d)


def validate():
    law, den, inc = clock()
    moments = law.T @ inc.astype(object)
    tests = arms = decisions = 0
    for panel in rows("predictions.jsonl"):
        p, action = panel["panel"], panel["probe"]
        t = tag(p)[0]
        for j, entry in enumerate(panel["slots"]):
            n = entry["n"]
            start = trial_data(p, j, np.full(LIMIT, action))[:n]
            check(sha256(start.tobytes()).hexdigest() == entry["prefix"], "Prefix")
            if not entry["alarm"]:
                continue
            a, z0 = orient(p, action, start)
            past = a*inc[z0].sum(axis=0)
            w = t @ np.array(entry["weights"])
            check(np.array_equal(w, rounded(past, n)), "Initial estimate")
            v = (G @ w).astype(object)
            cost = SCALE*int(w @ v)
            check(cost > 0, "Degenerate proposal")
            y = (2*Q*a)*(inc.astype(object) @ v)
            moment = (2*Q*a)*(moments @ v)
            residual = sum(abs(a*moment[1:]-2*Q*SCALE*den*v))
            c = [(sign*moment[0]+residual+den-1)//den for sign in (1, -1)]
            check(all(0 <= den*b-sign*moment[0]-residual < den
                      for b, sign in zip(c, [1, -1])), "Cube correction")
            raw_range = [sign*(r-threshold)-b for r in (min(y), max(y))
                         for threshold in (0, cost) for sign, b in zip((1, -1), c)]
            scale = max(1, 2*max(map(abs, raw_range)),
                        (sum(law[:, 0]*y**2)+den*cost-1)//(den*cost))
            for k, branch in enumerate(entry["branches"]):
                check((c, cost, scale) == (branch["c"], branch["cost"], branch["r"]),
                      "Unpooled calibration mismatch")
                raw = future(p, j, action, k)
                check(sha256(raw.tobytes()).hexdigest() == branch["receipt"]["measured"],
                      "Different continuation")
                _, z = orient(p, action, raw)
                ids = z.tolist()
                marks = [decision(ids, y, cost, c[int(r < 0)], scale, r)
                         for r in (1, 2, 4, 8, -8)]
                check(marks == branch["stops"], "Independent release check")
                tests += len(marks)
                for epoch in branch["epochs"]:
                    m = epoch["m"]
                    yes = [0 < u <= m for u in marks]
                    ok = [j for j, good in zip((1, 2, 4, 8), yes)
                          if good and (j != 8 or not yes[-1])]
                    pos = [j for j in (1, 2, 4, 8) if 8*sum(y[z[:m]]) > m*j*cost]
                    check([epoch[x] for x in ("full", "harm", "sample", "partial", "conflict")] ==
                          [8*int(8 in ok), yes[-1], max([0]+pos), max([0]+ok), all(yes[3:])],
                          "Different gate action")
                    total = a*inc[z[:m]].sum(axis=0)
                    check(np.array_equal(rounded(total, m), t @ epoch["restart"]) and
                          np.array_equal(rounded(past+total, n+m), t @ epoch["longer"]),
                          "Different controls")
                    decisions += 1
                arms += 1
    return dict(products=tests, branches=arms, checkpoints=decisions)

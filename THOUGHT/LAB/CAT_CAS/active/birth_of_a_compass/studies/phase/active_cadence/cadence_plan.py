"""Plan one or two waits using only the paid warm record and earlier replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from fractions import Fraction
import json

import numpy as np

from cadence_source import (HOME, ONE, PINS, SCALE, START, check, index, journal,
                            seal, source_hashes, star, tables, tapes)

WAIT = np.arange(1, 23)
FIRST = (START+WAIT) % 22
SECOND = (FIRST[:, None]+WAIT[None, :]) % 22
ROW = np.arange(22)


def value(g):
    # The first index names a wait, not an absolute phase. The
    # second wait starts at the time actually selected by the first.
    a = g[ONE, ONE]
    u = g[FIRST, ONE]
    v = g[SECOND, ONE]
    uv = g[FIRST[:, None], SECOND]
    hit = 2*a+28*u
    miss = 67*a-hit
    one = np.maximum(hit, 0)+np.maximum(miss, 0)
    hh = 2*hit[:, None]+28*(2*v+28*uv)
    mh = 2*miss[:, None]+28*(65*v-28*uv)
    hm = 67*hit[:, None]-hh
    mm = 67*miss[:, None]-mh
    on_miss = np.maximum(mm, 0)+np.maximum(mh, 0)
    on_hit = np.maximum(hm, 0)+np.maximum(hh, 0)
    planned = on_miss+on_hit
    after = np.stack([on_miss.argmax(axis=1), on_hit.argmax(axis=1)], axis=1)
    feedback = on_miss[ROW, after[:, 0]]+on_hit[ROW, after[:, 1]]
    return one, planned, feedback, after, (miss, hit), (mm, hm, mh, hh)


def balanced(count, unseen=False):
    # The most balanced binary partition of posterior clock mass.
    # This criterion ignores how each part would settle the decision.
    allowed = range(0, 22, 2 if unseen else 1)
    return min(allowed, key=lambda i: abs(2*count[FIRST[i]]-count[ONE]))


def quote1(i, leaves):
    return [i+1, 0, 0, sum((1 << b) for b in range(2) if leaves[b][i] > 0)]


def quote2(i, x, y, leaves):
    mask = sum(1 << b for b in range(4) if leaves[b][i, (x, y)[b % 2]] > 0)
    return [i+1, x+1, y+1, mask]


def policy(count, g, fixed, totals):
    one, planned, feedback, after, singles, leaves = value(g)
    i, j, l = fixed
    u, v = divmod(int(planned.argmax()), 22)
    k = int(feedback.argmax())
    x, y = map(int, after[k])
    a, b, c = int(one.argmax()), balanced(count), balanced(count, True)
    options = dict(passive=quote2(1, 1, 1, leaves),
                   fixed1=quote1(i, singles), split=quote1(b, singles),
                   unseen=quote1(c, singles), planned1=quote1(a, singles),
                   fixed2=quote2(j, l, l, leaves), planned2=quote2(u, v, v, leaves),
                   feedback=quote2(k, x, y, leaves))
    check(all(type(t) is int for z in options.values() for t in z), "Noninteger plan")
    scored = dict(passive=planned[1, 1], fixed1=one[i], split=one[b], unseen=one[c],
                  planned1=one[a], fixed2=planned[j, l], planned2=planned[u, v],
                  feedback=feedback[k])
    check(scored["passive"] == 0 and feedback[k] >= planned[u, v] >= 67*one[a],
          "Dominance or alias")
    check(c == 0, "Broken symmetry")
    for rule, mass in scored.items():
        totals[rule] = totals.get(rule, 0)+int(mass)
    return options


def records():
    return [json.loads(s) for s in (HOME/"policies.jsonl").read_bytes().splitlines()]


def payoff(total, probes):
    return Fraction(total*196, SCALE*67**probes*8978)


def run(write=False):
    histories, replies, receipts = tapes()
    count, signed = tables()
    one = np.zeros(22, dtype=object)
    two = np.zeros((22, 22), dtype=object)
    for history in histories:
        a, b = value(signed[index(history)])[:2]
        one += a
        two += b
    first = int(one.argmax())
    p, q = divmod(int(two.argmax()), 22)
    fixed = (first, p, q)
    raw, totals = bytearray(), {}
    for h in histories:
        i = index(h)
        options = policy(count[i], signed[i], fixed, totals)
        raw.extend(journal(dict(h=i, choices=options)))
    seal("policies.jsonl", bytes(raw), write)
    check(totals["fixed1"] == one.max() and totals["fixed2"] == two.max(), "Fixed")
    gain = {k: payoff(v, 1 if k in ("fixed1", "split", "unseen", "planned1") else 2)
            for k, v in totals.items()}
    hashes = source_hashes(HOME, [*PINS, "cadence_source.py", "cadence_plan.py", "policies.jsonl"])
    out = dict(hashes=hashes, tape=receipts, translations=star(), histories=len(histories),
               endings=len(replies), first=int(first+1), pair=[p+1, q+1],
               sums=totals, fixed1=one.tolist(), fixed2=two.tolist(),
               exact={k: str(v) for k, v in gain.items()}, gain={k: float(v) for k, v in gain.items()},
               one_improves=gain["planned1"] > gain["fixed1"] >= 0,
               feedback_improves=gain["feedback"] > gain["planned2"])
    seal("planning.json", out, write)
    print("Values", out["gain"], "best fixed", out["first"], out["pair"], flush=True)
    return out

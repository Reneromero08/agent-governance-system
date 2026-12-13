"""Match hard elapsed deadlines and the entire wait distribution.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from fractions import Fraction

import numpy as np

from cadence_source import HOME, SCALE, check, read, seal, source_hashes, tables
from cadence_plan import payoff, records, value

LOCK = {
    "DEADLINES.md": "c149565672f1b85b03d422fefda7a378ea516eee2a38d3565cc32663f0828db8",
    "planning.json": "5453bd9aede7368a5b6bc860732c52f9f3f7faa0fc2941f350f8d50c7713c967",
    "policies.jsonl": "b19eb828b921f589eae653ea054db7d035182ff60e41132125ce12ba2a5a25b9",
    "audit.json": "b10e42f949f153bdf9457bbaceaf262339172827ca5a79132aa7e1b18cfd5886",
}

FIRST = np.arange(22)[None, :]
LIMIT = np.arange(2, 45)[:, None]
SECOND = LIMIT-(FIRST+1)
COLUMNS = SECOND.clip(1, 22)-1
TOTAL = FIRST+FIRST.T+2


def under_limit(values):
    best = np.maximum.accumulate(values, axis=1)[FIRST, COLUMNS]
    best[SECOND < 1] = -1
    return best


def frontier(row):
    one, planned, _, _, _, (mm, hm, mh, hh) = value(row)
    first = np.maximum.accumulate(one)
    pair = under_limit(planned).max(axis=1)
    miss = under_limit(np.maximum(mm, 0)+np.maximum(mh, 0))
    hit = under_limit(np.maximum(hm, 0)+np.maximum(hh, 0))
    by_start = miss+hit
    fb = by_start.max(axis=1)
    check((fb >= pair).all() and (pair >= 0).all(), "Deadline feasibility")
    return first, pair, fb, fb > by_start[:, ::2].max(axis=1)


def schedules(n, rules, waits):
    i = rules["planned1"][0]-1
    waits["planned1"][i] += n[22]
    for key in ("planned2", "feedback"):
        i, x, y, _ = rules[key]
        hit = 2*n[22]+28*n[(20+i) % 22]
        waits[key][i-1, x-1] += 67*n[22]-hit
        waits[key][i-1, y-1] += hit


def yoke(waits, fixed, audit, plan):
    # Another case selects the times independently. Conditional on
    # these times the optimal decoder on this case is the fixed one.
    out = {}
    for rule, weights in waits.items():
        k = weights.ndim
        total = weights.sum()
        check(total == SCALE*67**(k-1), "Missing schedules")
        ticks = (weights*(FIRST[0]+1 if k == 1 else TOTAL)).sum()
        check(ticks*67**(3-k) == audit["totals"][rule]["ticks"], "Time matching")
        gain = payoff((weights*fixed[k]).sum(), k)/total
        observed = Fraction(plan["exact"][rule])
        out[rule] = dict(denominator=total, weights=weights.tolist(), ticks=ticks,
                         same_case=str(observed), independent=str(gain), difference=str(observed-gain),
                         independent_gain=float(gain), same_case_gain=float(observed))
    return out


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Timing controls changed")
    plan, audit = read("planning.json"), read("audit.json")
    fixed = {k: np.array(plan["fixed"+str(k)], dtype=object) for k in (1, 2)}
    waits = {k: np.zeros_like(fixed[1 if k == "planned1" else 2])
             for k in ("planned1", "planned2", "feedback")}
    single = np.zeros(22, dtype=object)
    pair, fb, strict, even = np.zeros((4, 43), dtype=object)
    n, g = tables()
    for h, entry in enumerate(records()):
        check(h == entry["h"], "Record order")
        schedules(n[h], entry["choices"], waits)
        a, b, c, must = frontier(g[h])
        single += a
        pair += b
        fb += c
        strict += (c > b).astype(object)*n[h, 22]
        even += must.astype(object)*n[h, 22]
    f1 = np.maximum.accumulate(fixed[1])
    f2 = [max(fixed[2][TOTAL <= t]) for t in range(2, 45)]
    for rule, line in (("fixed1", f1), ("fixed2", f2), ("planned1", single),
                       ("planned2", pair), ("feedback", fb)):
        check(line[-1] == plan["sums"][rule] and sorted(line) == list(line), "Unbounded score")
    check((single >= f1).all() and (pair >= f2).all(), "Beat fixed")
    check(strict[-1] == audit["strict"]["strict_feedback_mass"] and
          even[-1] == audit["strict"]["must_even_first_mass"], "Unbounded frequency")
    results = dict(hashes=source_hashes(HOME, [*LOCK, "time_prices.py"]),
                   prefix_denominator=SCALE, yoke=yoke(waits, fixed, audit, plan),
                   one=[dict(ticks=i+1, fixed=f1[i], planned=a) for i, a in enumerate(single)],
                   two=[dict(ticks=i+2, fixed=f2[i], planned=b, feedback=fb[i],
                             strict_mass=strict[i], must_even_mass=even[i]) for i, b in enumerate(pair)])
    for k, key in enumerate(("one", "two"), 1):
        for r in results[key]:
            r["gain"] = {name: float(payoff(r[name], k))
                         for name in ("fixed", "planned", "feedback") if name in r}
    seal("deadlines.json", results, write)
    print("Feedback wins under", sum(int(a > b) for a, b in zip(fb, pair)), "of 43 deadlines")
    return results

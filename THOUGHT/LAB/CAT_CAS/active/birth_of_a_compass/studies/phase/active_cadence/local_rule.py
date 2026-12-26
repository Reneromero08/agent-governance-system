"""Recover spatial rules from the optimum and test all histories and first actions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from collections import Counter
from fractions import Fraction

from cadence_source import HOME, SCALE, bits, check, read, seal, source_hashes, tables
from cadence_plan import records, value

LOCK = {
    "planning.json": "5453bd9aede7368a5b6bc860732c52f9f3f7faa0fc2941f350f8d50c7713c967",
    "policies.jsonl": "b19eb828b921f589eae653ea054db7d035182ff60e41132125ce12ba2a5a25b9",
    "audit.json": "b10e42f949f153bdf9457bbaceaf262339172827ca5a79132aa7e1b18cfd5886",
}
ALL = set(range(22))
ODD = set(range(1, 22, 2))


def nearest(x, group):
    return min((z-x-1) % 22+1 for z in group)


def rule(history):
    # Work only on the observed ring. No posterior or numerical
    # schedule values are inputs to this policy.
    hits = {2*i for i, mark in enumerate(history) if mark}
    missed = ALL-ODD-hits
    border = {j: {(j-1) % 22, (j+1) % 22} for j in ODD}
    gaps = [{j for j in ODD if len(border[j] & hits) == b} for b in range(3)]
    m = len(hits)
    p = min(len(gaps[2]), 2)
    one = [1, 0, 0, 0]
    if 1 <= m <= 5 and (m <= 3 or p):
        one = [nearest(20, gaps[2] or gaps[1]), 0, 0, 2]
    if m == 0 or m >= 8 or (m == 5 and not p):
        return one, [1, 1, 1, 0], ALL, (m, p)
    if not p:
        starts = {x for j in gaps[1] for x in border[j] & missed}
        if m == 4:
            starts = starts | gaps[1]
        d = nearest(20, starts)
        x = (20+d) % 22
        if x in ODD:
            near = border[x] & missed
        else:
            near = {j for j in gaps[1] if x in border[j]}
        hit = nearest(x, near)
        miss = 1 if m == 4 else nearest(x, gaps[1]-near)
        return one, [d, miss, hit, 8 if m == 4 else 12], starts, (m, p)
    d = nearest(20, gaps[2])
    x = (20+d) % 22
    again = nearest(x, gaps[2])
    if m <= 4:
        plan = [d, again, 1, 14]
    elif m == 5:
        plan = [d, again, nearest(x, gaps[0]), 6]
    else:
        plan = [d, 1, again, 8]
    return one, plan, gaps[2], (m, p)


def wager(n, row, h):
    one, pair, fb, after, single, leaves = value(row)
    def offer(d):
        mass = 2*n[22]+28*n[(20+d) % 22]
        return dict(wait=d, position=(20+d) % 22, hit=str(Fraction(mass, 67*n[22])),
                    if_hit=str(Fraction(196*single[1][d-1], 8978*mass)))
    return dict(history=h, one=one.tolist(), best_pair=pair.max(), feedback=fb.tolist(),
                fixed_first=offer(1), chosen=offer(3),
                branch_waits=(after[1]+1).tolist(),
                leaves=[x[1, after[1, j % 2]] for j, x in enumerate(leaves)])


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Changed policy")
    n, g = tables()
    classes, odd, all_mass, counts = {}, {}, Counter(), Counter()
    for h, entry in enumerate(records()):
        hist = bits(h)
        a, z, starts, (m, p) = rule(hist)
        menu = entry["choices"]
        check(h == entry["h"] and menu["planned1"] == a and menu["feedback"] == z,
              "Local policy at "+str(h))
        one, pair, fb, _, single, _ = value(g[h])
        check(starts == {(21+i) % 22 for i, v in enumerate(fb) if v == fb.max()},
              "All tied starting positions")
        check((fb.max() > pair.max()) == ((p == 0 and 1 <= m <= 3) or (p > 0 and m == 5)),
              "Feedback threshold")
        label = (m, p)
        row = (n[h, 22], one.max(), pair.max(), fb.max())
        check(row == classes.setdefault(label, row), "Insufficient profile")
        counts[label] += 1
        all_mass[label] += n[h, 22]
        for j in ODD:
            i = (j-21) % 22
            b = hist[j//2]+hist[(j//2+1) % 11]
            off = tuple(x[i] for x in single)
            check(off == odd.setdefault((m, b), off) and off[0] < 0 and
                  (off[1] > 0) == (b > 0 and m <= 2*b+1), "One-step sign")
        check(not any(one[1::2]), "Revisit profitable alone")
    check(sum(all_mass.values()) == SCALE, "Missing histories")
    out = dict(hashes=source_hashes(HOME, [*LOCK, "local_rule.py"]),
               prefix_denominator=SCALE, example=wager(n[2], g[2], 2),
               profiles=[dict(hits=m, pairs_capped=p, histories=counts[m, p], mass=all_mass[m, p],
                              per_history=list(classes[m, p])) for m, p in sorted(classes)],
               singles=[dict(hits=m, border=b, miss=a, hit=c) for (m, b), (a, c) in sorted(odd.items())])
    seal("rule.json", out, write)
    print("Local policy verified", len(classes), "value profiles and", len(odd), "gap classes")
    return out

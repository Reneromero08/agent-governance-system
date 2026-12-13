"""Audit all clock words, posterior sums, schedule optima, actions and elapsed costs.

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

import numpy as np

from cadence_source import (HOME, POP, SCALE, check, index, read, seal, source_hashes,
                            tables, tapes)
from cadence_plan import records

LOCK = {
    "planning.json": "5453bd9aede7368a5b6bc860732c52f9f3f7faa0fc2941f350f8d50c7713c967",
    "policies.jsonl": "b19eb828b921f589eae653ea054db7d035182ff60e41132125ce12ba2a5a25b9",
    "cost_check.json": "2c1f4cd1153cfa092346fa3bd40e7fb31e03d8a3b725fe92783c733729c00ac1",
}
DEN = SCALE*67*67


def direct():
    # Cartesian product within each legal density. No neighbor
    # coefficients, closed forms or passive identity used to score.
    all_bits = np.arange(2048)[:, None] >> np.arange(11) & 1
    counts = all_bits.sum(axis=1)
    shape = (2048, 23, 23)
    total, buy, signed = (np.zeros(shape, dtype=np.int64) for _ in range(3))
    histogram = Counter()
    for h, e in enumerate(all_bits):
        odds = all_bits[counts == 8-sum(e)]
        if not len(odds):
            continue
        x = np.ones((len(odds), 23), dtype=np.int64)
        x[:, :22:2] = e
        x[:, 1:22:2] = odds
        c = (x[:, :22]*np.roll(x[:, :22], 1, axis=1)).sum(axis=1)
        histogram.update(c.tolist())
        score = 11*c-32
        total[h] = x.T @ x
        good = x[score > 0]
        buy[h] = good.T @ good
        signed[h] = x.T @ (x*score[:, None])
    check(sum(histogram.values()) == POP and
          int(buy[:, 22, 22].sum()) == read("cost_check.json")["favorable"], "World coverage")
    return total, buy, signed, histogram


def undo(z, ref):
    # Invert every warm-observation coordinate in reverse order.
    a = z.copy()
    for j in reversed(range(11)):
        b = a.reshape((-1, 2, 1 << j)+a.shape[1:])
        miss, hit = b[:, 0], b[:, 1]
        low = 30*miss-37*hit
        high = 65*hit-2*miss
        b[:, 0], b[:, 1] = low//1876, high//1876
        check((low == 1876*b[:, 0]).all() and (high == 1876*b[:, 1]).all(), "Inexact inverse")
    check(np.array_equal(a, ref), "Rendering of complete clocks")


def render(z):
    # Independent factorization by pairs of coordinates, in reverse.
    w = np.asarray([[65, 37], [2, 30]], dtype=object)
    pack = np.kron(w, w)
    mass = z.astype(object)
    for j in (9, 7, 5, 3, 1, 0):
        mat = w if j == 0 else pack
        here = mass.reshape(-1, len(mat), (1 << j)*23*23)
        here[:] = mat @ here
    return mass


def priced(row, x, a, y=None, b=None):
    l, h = (2, 30) if a else (65, 37)
    if y is None:
        return l*(row[22, 22]-row[x, 22])+h*row[x, 22]
    m, n = (2, 30) if b else (65, 37)
    hh = row[x, y]
    hl, lh = row[x, 22]-hh, row[22, y]-hh
    ll = row[22, 22]-hh-hl-lh
    return l*m*ll+l*n*lh+h*m*hl+h*n*hh


def best(row, at, tails):
    # Columns are absolute clock positions here. Lookup in chronological
    # order only for tie breaking, independently of the policy generator.
    x, y = np.arange(22)[:, None], np.arange(22)[None, :]
    singles = [priced(row, x[:, 0], a) for a in range(2)]
    singles = np.maximum(singles, 0).sum(axis=0)
    leaves = [np.maximum(priced(row, x, a, y, b), 0) for a, b in tails]
    first = [(20+i) % 22 for i in range(1, 23)]
    grid = np.stack([leaves[0]+leaves[2], leaves[1]+leaves[3]])
    # Index each row by its next legal delay.
    grid = grid[:, at[0], at[1]]
    pair = grid[0]+grid[1]
    both = grid.max(axis=2).sum(axis=0)
    i = int(both.argmax())
    return singles[first], pair, both, [i+1, int(grid[0, i].argmax())+1, int(grid[1, i].argmax())+1]


def follow(plan, mass, favorable, value, tails, out):
    d, x, y, decisions = plan
    single = x == 0
    check(1 <= d <= 22 and ((x == y == 0) or (1 <= x <= 22 and 1 <= y <= 22)), "Wait")
    check(0 <= decisions < (4 if single else 16), "Action bits")
    i = (20+d) % 22
    for t, (a, b) in enumerate(tails[:2] if single else tails):
        k = (x, y)[a]
        j = (i+k) % 22
        args = (i, a) if single else (i, a, j, b)
        n, good, profit = [priced(z, *args)*(67 if single else 1) for z in (mass, favorable, value)]
        buy = bool(decisions >> t & 1)
        check(0 <= good <= n and n > 0 and buy == (profit > 0), "Terminal action")
        out["mass"] += n
        out["ticks"] += n*(d+k)
        out["first_even"] += n*(i % 2 == 0)
        out["branching"] += n*(x != y)
        out["repeated"] += n*(k == 22)
        out["favorable"] += good
        if buy:
            out["net"] += profit
            out["good_buy"] += good
            out["bad_buy"] += n-good
            out["buy"] += n


def audit():
    count, g = tables()
    population, favorable, scores, histogram = direct()
    undo(count, population[:, :, 22])
    undo(g, scores)
    total, favor = render(population), render(favorable)
    check(np.array_equal(count, total[:, :, 22]), "Path weights")
    histories, tails, receipts = tapes()
    d = read("planning.json")
    check(receipts == d["tape"], "Tape mismatch")
    outcomes, extra = {}, Counter()
    one = np.zeros(22, dtype=object)
    two = np.zeros((22, 22), dtype=object)
    i = (20+np.arange(1, 23)[:, None]) % 22
    at = (i, (i+np.arange(1, 23)[None, :]) % 22)
    for h, entry in zip(histories, records(), strict=True):
        t = index(h)
        check(entry["h"] == t, "Order")
        rules = entry["choices"]
        a, b, c, route = best(g[t], at, tails)
        one += a
        two += b
        check(int(a.argmax())+1 == rules["planned1"][0], "First schedule")
        u, v = divmod(int(b.argmax()), 22)
        check(rules["planned2"][:3] == [u+1, v+1, v+1] and
              rules["feedback"][:3] == route, "Adaptive schedule")
        check(rules["fixed1"][0] == d["first"] and rules["fixed2"][:3] ==
              [d["pair"][0], d["pair"][1], d["pair"][1]], "Fixed schedules")
        check(rules["passive"][:3] == [2, 2, 2] and rules["unseen"][0] == 1, "Controls")
        mass = count[t, 22]
        split = [count[t, j]*(mass-count[t, j]) for j in i[:, 0]]
        check(split.index(max(split))+1 == rules["split"][0], "Geometry")
        for label, condition in (("strict_one", a.max() > a[d["first"]-1]),
                                 ("strict_feedback", c.max() > b.max()),
                                 ("must_even_first", c.max() > max(c[::2])),
                                 ("useful", a.max() > 0)):
            if condition:
                extra[label+"_histories"] += 1
                extra[label+"_mass"] += mass
        for key, route in rules.items():
            follow(route, total[t], favor[t], g[t], tails, outcomes.setdefault(key, Counter()))
    check(one.tolist() == d["fixed1"] and two.tolist() == d["fixed2"], "Every fixed wait")
    check(int(one.argmax())+1 == d["first"] and
          [v+1 for v in divmod(int(two.argmax()), 22)] == d["pair"], "Fixed optima")
    for k, item in outcomes.items():
        check(item["mass"] == DEN and item["favorable"] == sum(
            v for c, v in histogram.items() if c >= 3)*67**13, "Probability totals")
        check(Fraction(196*item["net"], 8978*DEN) == Fraction(d["exact"][k]), "Profit")
    return outcomes, extra, histogram


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Input changes")
    outcomes, extra, hist = audit()
    info = {k: {a: v[a]/DEN for a in ("ticks", "first_even", "branching", "repeated", "good_buy",
                                     "bad_buy", "buy", "favorable")} for k, v in outcomes.items()}
    out = dict(hashes=source_hashes(HOME, [*LOCK, "payoff_audit.py"]),
               histogram={str(k): v for k, v in sorted(hist.items())}, common_denominator=DEN,
               prefix_denominator=SCALE, totals={k: dict(v) for k, v in outcomes.items()},
               probabilities=info, strict=dict(extra))
    seal("audit.json", out, write)
    print("Verified complete distributions and choices", extra, flush=True)
    return out

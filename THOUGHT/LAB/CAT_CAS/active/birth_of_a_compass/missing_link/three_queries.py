"""Aggregate adaptive and prepaid strategies over every paid prefix and fee.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from fractions import Fraction

from link_source import (FEES, HOME, MAIN, SCALE, UNIT, check, digest, journal,
                         read, representatives, seal, source_hashes)
from link_prices import PAY, PRICE, Q, Prices
from link_tree import Last, optimize
from two_queries import solve

PIN = "ba52c2311009ca54b65cf1be91a06f934cfe9cc6a63ef446d9cc92fa4a934006"
WEIGHT = 22*SCALE*PRICE*Q**3
DEN = WEIGHT*UNIT


def trace(end, tree):
    p = end.p
    counts = Counter()
    if tree == 0:
        counts["stop0"] = p.fee
        return counts
    x = tree[0]
    counts["starts_"+("link" if x >= 22 else "A" if x >= 11 else "B")] = p.fee
    for a, nxt in enumerate(tree[1:]):
        if nxt == 0:
            counts["stop1"] += p.first[x, a]
            continue
        y = nxt[0]
        for b, tail in enumerate(nxt[1:]):
            z, best, w, code = end.state(x, a, y, b)
            if isinstance(tail, list):
                check(tail[0] == code, "Final question")
                counts["stop3"] += w
                counts["gross"] += best
            else:
                check(tail == int(z > 0), "Early release")
                counts["stop2"] += w
                counts["gross"] += z
    check(sum(counts["stop"+str(j)] for j in (1, 2, 3)) == p.fee, "Path draw weights")
    return counts


def measure(end, fee, cap, planned):
    p = end.p
    prices, tree = optimize(end, fee, cap)
    stats = trace(end, tree)
    stats["spent"] = sum(k*stats["stop"+str(k)] for k in range(4))
    check(stats["gross"]-fee*stats["spent"] == prices["best"], "Cost balance")
    pair, two_reads, two_links = planned
    fixed2 = max(0, pair-2*fee*p.fee)
    fixed = fixed2 if cap == 2 else max(fixed2, max(two_reads, two_links)-3*fee*p.fee)
    check(prices["best"] >= fixed, "Lost planned strategy")
    stats["planned"] = fixed
    stats["reading_first"] = max(prices["A"], prices["B"])
    stats["link_first"] = prices["link"]
    stats["net"] = prices["best"]
    stats["beats_plan"] = p.fee*int(prices["best"] > fixed)
    for kind in ("link", "A", "B"):
        if prices[kind] > max(v for k, v in prices.items() if k not in (kind, "best")):
            stats["requires_"+kind] = p.fee
    return dict(net=prices["best"], by_first=prices, tree=tree, fixed=fixed), stats


def summarize(t, fee, cap):
    check(sum(t["stop"+str(k)] for k in range(4)) == WEIGHT, "Paid paths")
    amounts = {key: t[key]/DEN for key in ("net", "planned", "reading_first", "link_first", "gross")}
    charges = fee*t["spent"]/DEN
    return dict(fee=fee, cap=cap, amounts=amounts, charges=charges,
                mean_count=t["spent"]/WEIGHT, sums=dict(t),
                probabilities={k: t[k]/WEIGHT for k in
                               ("stop0", "stop1", "stop2", "stop3", "starts_A", "starts_B",
                                "starts_link", "requires_A", "requires_B", "requires_link", "beats_plan")})


def run(write=False):
    check(digest("pair.json") == PIN, "Two-question record")
    counts, receipts = representatives()
    records = bytearray()
    sums = {(fee, cap): Counter() for fee in FEES for cap in (2, 3)}
    for h, count in sorted(counts.items()):
        p = Prices(h)
        last = Last(p)
        planned = p.prepaid()
        check(planned[0] == solve(h, 1, 10)[0]["planned"]*10*67*Q*PAY, "Pair pricing")
        rows = []
        for fee in FEES:
            for cap in (2, 3):
                plan, stats = measure(last, fee, cap, planned)
                if cap == 3:
                    check(plan["net"] >= rows[-1]["net"], "Cap nesting")
                if fee == 0 and cap == 2:
                    check(plan["net"] == planned[0], "Two-step feedback")
                rows.append(dict(fee=fee, cap=cap, **plan))
                sums[fee, cap].update({k: count*v for k, v in stats.items()})
        records.extend(journal(dict(h=h, multiplicity=count, n=p.n, weight=p.fee,
                                    gross_by_sequence=planned, policies=rows)))
    seal("trees.jsonl", bytes(records), write)
    cases = [summarize(z, f, k) for (f, k), z in sums.items()]
    pair = read("pair.json")["cases"][2]
    check(pair["noise"] == [1, 10] and Fraction(sums[0, 2]["net"], DEN) ==
          Fraction(pair["exact"]["best"]), "Free pair")
    for cap in (2, 3):
        col = [r for r in cases if r["cap"] == cap]
        check(all(b["sums"][k] <= a["sums"][k] for a, b in zip(col, col[1:])
                  for k in ("spent", "net")), "Cost monotonicity")
    deps = ["pair.json", "link_prices.py", "link_tree.py", "three_queries.py", "trees.jsonl"]
    out = dict(hashes=source_hashes(HOME, deps), tape=receipts, representatives=len(counts),
               denominator=DEN, path_weight=WEIGHT, units=UNIT, primary=MAIN, cases=cases)
    seal("budget.json", out, write)
    return out

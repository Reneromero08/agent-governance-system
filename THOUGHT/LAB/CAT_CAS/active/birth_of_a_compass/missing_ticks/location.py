"""Compute the optimal exact timestamp probability and count indistinguishable locations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from math import comb
from statistics import mean

from elapsed import (EDGES, GAPS, HOME, PINS, TRAIN, cases, check, scenario,
                     seal, source_hashes, universe)

WIDTH = len(GAPS)
START = TRAIN+GAPS.start


def shape(word):
    # Only the positions between the earliest and latest candidate gaps
    # vary with the missing index. Delete all equal-weight factors.
    window = [word[(START+t) % len(word)] for t in range(WIDTH)]
    return window[0], sum(a != b for a, b in zip(window, window[1:]))


def masses(high):
    # Marginalize first symbols and partner identity within each
    # group. Group observations retain every likelihood ratio.
    return (60, 7) if high else (4, 63)


@cache
def optimal(first, changes):
    # R = best likelihood among all splits so far / no-shift likelihood.
    # Track the nominal ticket mass of paths having the same exact ratio.
    table = {Fraction(1): 1}
    for i in range(changes):
        b = first ^ (i % 2)
        out = defaultdict(int)
        for normal, shifted in zip(masses(b), masses(1-b)):
            for ratio, count in table.items():
                new = max(Fraction(1), ratio*shifted/normal)
                out[new] += count*normal
        table = dict(out)
    check(sum(table.values()) == 67**changes, "Missing paths")
    total = sum(q*n for q, n in table.items())
    check(total.denominator == 1, "Noninteger maximum mass")
    check(67**changes <= total <= (changes+1)*67**changes, "Optimal range")
    return total.numerator


def probability(first, changes):
    return Fraction(optimal(first, changes), WIDTH*67**changes)


def balanced(p):
    # Uniform initial phase lets us label the start of this window zero.
    # Count each circular edge once per occurrence in the first 55 steps.
    k = 4*p//11
    multiplicity = Counter(j % p for j in range(WIDTH-1))
    states = Counter({(x, x, x, 0): 1 for x in (0, 1)})
    for i in range(1, p):
        nxt = Counter()
        for (first, last, ones, changes), count in states.items():
            for b in (0, 1):
                if ones+b <= k <= ones+b+p-1-i:
                    diff = (b != last)*multiplicity[i-1]
                    nxt[first, b, ones+b, changes+diff] += count
        states = nxt
    out = Counter()
    for (first, last, ones, changes), count in states.items():
        check(ones == k, "Density")
        out[first, changes+(last != first)*multiplicity[p-1]] += count
    check(sum(out.values()) == comb(p, k), "Word census")
    return out


def census(p):
    shapes = balanced(p)
    if p > 11:
        # At this density any shorter period is a multiple of eleven.
        # For p = 22 or 33 that can only be 11.
        shapes.subtract(balanced(11))
    check(min(shapes.values()) >= 0, "Subtraction")
    return Counter({k: v for k, v in shapes.items() if v})


def detail(shapes):
    n = sum(shapes.values())
    ideal = sum(v*probability(*k) for k, v in shapes.items())/n
    silent = Fraction(sum((d+1)*v for (b, d), v in shapes.items()), WIDTH*n)
    return dict(words=n, exact=str(ideal), chance=float(ideal),
                noiseless=str(silent), upper=float(silent),
                shapes=[[b, d, v, optimal(b, d)] for (b, d), v in sorted(shapes.items())])


def estimate(word, chart, paid):
    # Only the exact-index diagnostic knows the one-gap promise.
    edges = [set(EDGES[v]) for v in universe()[0][chart]]
    score = []
    for gap in GAPS:
        num = 1
        for i in range(GAPS.start, GAPS.stop-1):
            u, v = paid[i]
            adjacent = bool(edges[u] & edges[v])
            mode = word[(TRAIN+i+int(i >= gap)) % len(word)]
            num *= masses(mode)[int(not adjacent)]
        score.append(num)
    return GAPS[score.index(max(score))]


def run(write=False):
    panel, events = Counter(), []
    for i, (game, fit, word) in enumerate(cases()):
        paid, _, skips, _ = scenario(i)
        at = skips["single"].index(1)
        b, d = shape(word)
        panel[b, d] += 1
        fitted = estimate(fit["word"], fit["chart"], paid["single"])
        ideal = estimate(word, game["truth"], paid["single"])
        events.append(dict(case=i, first=b, changes=d, actual=at, fitted=fitted, ideal=ideal))
    full = {str(p): detail(census(p)) for p in (11, 22, 33)}
    rec = dict(hashes=source_hashes(HOME, [*PINS, "elapsed.py", "location.py"]),
               full=full, across_periods={k: str(mean(Fraction(v[k]) for v in full.values()))
                                         for k in ("exact", "noiseless")},
               panel=detail(panel), events=events,
               correct={k: sum(e["actual"] == e[k] for e in events) for k in ("fitted", "ideal")})
    seal("location.json", rec, write)
    print("Timestamp", rec["correct"], "panel optimum", rec["panel"]["chance"],
          "noiseless ceiling", rec["panel"]["upper"])
    for key, r in full.items():
        print(key, r["words"], r["chance"], r["upper"])
    return rec

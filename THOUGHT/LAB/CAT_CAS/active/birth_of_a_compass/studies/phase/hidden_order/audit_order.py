"""Verify conditional values by literal words, independent observation matrices and all probe pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from collections import Counter
from fractions import Fraction
from math import comb

import numpy as np

from order_source import HOME, SETTINGS, check, digest, read, rows, seal, source_hashes

PIN = "f283e94cc67fd76f64e8e0b36b8b39f9cad293a23b3b8f2ea83fdc4864490a34"


def orders(label):
    # Build forward traversals as alternating lists of named positions.
    cycles = []
    for head in range(1, 22, 2):
        for direction in (-2, 2):
            cycle = [v for i in range(11) for v in (2*i, (head+direction*i) % 22)]
            if label != "none" and 1 not in (cycle[1], cycle[-1]):
                continue
            if label in ("neighbors", "full") and 21 not in (cycle[1], cycle[-1]):
                continue
            if label == "full" and {cycle[1], cycle[3]} != {1, 3}:
                continue
            cycles.append(cycle)
    return cycles


def population(k, cycles):
    # Direct adjacency products, no formula for incident types.
    x = (np.arange(2048)[:, None] >> np.arange(11)) & 1
    odd = {t: x[x.sum(axis=1) == t] for t in range(k+1)}
    mass = np.zeros((2048, 23, 23), dtype=np.int64)
    ticket = np.zeros_like(mass)
    perfect = 0
    for e, left in enumerate(x):
        r = k-int(sum(left))
        if r < 0:
            continue
        right = odd[r]
        words = np.ones((len(right), 23), dtype=np.int64)
        words[:, :22:2] = left
        words[:, 1::2] = right
        total = np.zeros(len(words), dtype=np.int64)
        for cycle in cycles:
            weights = 1+14*words[:, cycle]
            total += (weights*np.roll(weights, 1, axis=1)).sum(axis=1)
        mass[e] = words.T @ words
        ticket[e] = words.T @ (words*total[:, None])
        perfect += int(np.maximum(0, 11*total-67*(22+14*k)*len(cycles)).sum())
    check(mass[:, 22, 22].sum() == comb(22, k), "Population")
    return mass, ticket, Fraction(perfect, comb(22, k)*len(cycles)*67*(22+14*k))


def mix(z, low, high):
    # Matrix products along the eleven warm coordinates. Python
    # integers hold every intermediate without rounding.
    mat = np.array([[67-low, 67-high], [low, high]], dtype=object)
    out = z.astype(object)
    for j in reversed(range(11)):
        a = out.reshape((-1, 2, (1 << j)*23*23))
        a[:] = mat @ a
    return out


def expand(v, low, high):
    # Split into the four true bit combinations for a pair and
    # apply each observation row separately, including repeats.
    hi = v[:22, :22]
    right = v[22, :22][None, :]-hi
    left = v[:22, 22][:, None]-hi
    lo = v[22, 22]-left-right-hi
    matrix = ((67-low, 67-high), (low, high))
    blocks = []
    for c, d in matrix:
        for a, b in matrix:
            blocks.append((a*c)*lo+(a*d)*right+(b*c)*left+(b*d)*hi)
    return np.stack(blocks)


def choose(z, plan):
    m, h, u, v = np.maximum(0, z)
    fixed = (m+h+u+v).max()
    best = (m+u).max(axis=1)+(h+v).max(axis=1)
    first = np.maximum(0, z[0]+z[2])[:, 0]+np.maximum(0, z[1]+z[3])[:, 0]
    passive = max(0, sum(z[:, 0, 0]))
    start = plan[0]-2
    raw, adjusted = 0, 0
    for bit in range(4):
        mass = z[bit, start, (start+plan[1+bit % 2]) % 22]
        raw += mass if plan[3] & (1 << bit) else 0
        adjusted += max(mass, 0)
    optimum = best.max()
    tied = [j for j in range(22) if best[j] == optimum]
    even = all(j % 2 == 0 for j in tied)
    zero = all(first[j] == passive for j in tied)
    strict = optimum > fixed
    return (dict(initial=passive, single=first.max(), planned=fixed, feedback=optimum, frozen=raw,
                 reprice=adjusted),
            dict(must_revisit=even, must_zero=zero, both=even and zero, strict=strict,
                 strict_revisit=strict and even and zero), best[::2].max(), best[1::2].max())


def run(write=False):
    check(digest("shapes.json") == PIN, "Value input")
    profiles, transfer = read("shapes.json"), read("transfer.json")
    checks = {tuple(x["key"]): list(map(Fraction, x["exact"])) for x in profiles["profiles"]}
    expected = transfer["laws"]+transfer["disclosures"][:-1]
    old = [x["choices"]["feedback"] for x in rows("../active_cadence/policies.jsonl")]
    reports = []
    for sid, name in dict.fromkeys((r["setting"], r["disclosure"]) for r in expected):
        cycles = orders(name)
        k, lo, hi = SETTINGS[sid]
        n, a, cap = population(k, cycles)
        if sid == 0:
            check(cap == Fraction(read("lifts.json")["cases"][name]["exact"]), "Perfect value")
        n = mix(n, lo, hi)
        a = mix(a, lo, hi)
        denom = 67*(22+14*k)*len(cycles)
        sample = [r for r in expected if (r["setting"], r["disclosure"]) == (sid, name)]
        degrees = {r["gross"]*2: (Counter(), Counter(), {}) for r in sample}
        validate = sid == 0 and name == "full"
        witnesses = set(profiles["twice_returns"]) if validate else set()
        for h in range(2048):
            warm = format(h, "011b")
            count = warm.count("1")
            runs = sum(a != b for a, b in zip(warm, warm[1:]+warm[0]))//2
            key = count, min(2, 11-count-runs), min(2, count-runs)
            fee = expand(n[h], lo, hi)*denom
            revenue = expand(a[h], lo, hi)
            for gross in sorted(set(degrees) | witnesses):
                result, events, even, odd = choose(gross*revenue-2*fee, old[h])
                if gross in witnesses:
                    index = profiles["twice_returns"].index(gross)
                    check(Fraction(result["feedback"], 2*denom*67**2*n[h, 22, 22]) ==
                          checks[key][index], "Separating value")
                if gross in degrees:
                    sums, flags, classes = degrees[gross]
                    for label, v in result.items():
                        check(v % 2 == 0, "Unscaled money")
                        sums[label] += v//2
                    for label, val in events.items():
                        flags[label] += val*n[h, 22, 22]
                    values = (result["initial"], result["single"], result["planned"], even, odd)
                    classes.setdefault((count, key[2]), set()).add(values)
        for r in sample:
            sums, flags, classes = degrees[2*r["gross"]]
            check(dict(sums) == r["sums"] and dict(flags) == r["event_mass"], "Transfer mismatch")
            check(r["denominator"] == denom*comb(22, k)*67**13, "Value denominator")
            check(sum(len(v) > 1 for v in classes.values()) == r["split_profiles"], "Profile split")
        print("Verified raw tables and decisions", sid, name, flush=True)
        reports.append(dict(setting=sid, disclosure=name, graphs=len(cycles),
                            histories=2048, prices=sorted(set(degrees) | witnesses)))
        del n, a
    out = dict(hashes=source_hashes(HOME, ["shapes.json", "audit_order.py"]),
               twice_returns_checked=reports, profiles=len(checks), histories=2048)
    seal("audit.json", out, write)
    return out

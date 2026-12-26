"""Reprice the frozen ring policy and search every two-probe tree on each new law.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb

from edge_moments import Integrator, search
from lifts import families
from order_source import (HOME, SETTINGS, check, digest, read, seal, source_hashes)
from cadence_plan import records

PIN = "1c751bc3d94d915f7b2af08f82734f76ffe8f9bbc008570fb2b8b9dbe6a7b0e9"


def profile(h):
    n = h.bit_count()
    adjacent = (h & ((h >> 1) | ((h & 1) << 10))).bit_count()
    return n, min(2, adjacent)


def analyze(setting_id, group, weights, returns, baseline):
    setting = SETTINGS[setting_id]
    k = setting[0]
    solver = Integrator(setting, weights)
    mass = comb(22, k)*67**11
    denom = mass*67**2*solver.graphs*67*(22+14*k)
    results = {price: (Counter(), Counter(), defaultdict(dict)) for price in returns}
    seen = 0
    for h, entry in enumerate(baseline):
        check(entry["h"] == h, "Frozen policy order")
        n, c = solver.tables(h)
        prob = n[22, 22]
        seen += prob
        for price, (t, freq, patterns) in results.items():
            z = solver.signed(n, c, price)
            scores, flags, even, odd = search(setting, z, entry["choices"]["feedback"])
            t.update(scores)
            for flag, ok in flags.items():
                freq[flag] += prob*ok
            core = (prob, scores["initial"], scores["single"], scores["planned"], even, odd)
            patterns[profile(h)].setdefault(core, h)
    check(seen == mass, "Word and sensor weights")
    rows = []
    for price, (t, freq, patterns) in results.items():
        check(len(patterns) == 20, "Initial profiles")
        varying = {str(key): list(grouping.values()) for key, grouping in sorted(patterns.items())
                   if len(grouping) > 1}
        sample = None
        for key, states in sorted(patterns.items()):
            if len(states) > 1:
                sample = [dict(h=h, scores=values) for values, h in list(states.items())[:2]]
                break
        row = dict(setting=setting_id, disclosure=group, gross=price,
                   prefix_denominator=mass, denominator=denom, sums=dict(t),
                   gain={tag: v/denom for tag, v in t.items()}, event_mass=dict(freq),
                   chance={tag: v/mass for tag, v in freq.items()},
                   split_profiles=len(varying), witness=sample)
        rows.append(row)
    print("Priced", group, setting, returns, flush=True)
    return rows


def run(write=False):
    check(digest("lifts.json") == PIN, "Changed disclosures")
    weights = families()
    old = records()
    transfer = [x for i in range(len(SETTINGS))
                for x in analyze(i, "full", weights["full"], (10, 11, 12), old)]
    base = transfer[1]
    original = read("../active_cadence/planning.json")["exact"]
    for key, previous in (("feedback", "feedback"), ("frozen", "feedback"), ("reprice", "feedback"),
                          ("single", "planned1"), ("planned", "planned2")):
        check(Fraction(base["sums"][key], base["denominator"]) == Fraction(original[previous]),
              "Parent score "+key)
    check(base["event_mass"]["both"] == read("../active_cadence/audit.json")["strict"]["must_even_first_mass"],
          "Parent forced revisit")
    partial = [analyze(0, key, w, (11,), old)[0] for key, w in weights.items() if key != "full"]+[base]
    caps = read("lifts.json")["cases"]
    for row in partial:
        ceiling = Fraction(caps[row["disclosure"]]["exact"])
        check(Fraction(row["sums"]["feedback"], row["denominator"]) <= ceiling, "Perfect information")
    check(partial[0]["sums"]["feedback"] == 0, "False value under unknown weave")
    files = ["lifts.json", "edge_moments.py", "transfer_order.py",
             "../active_cadence/policies.jsonl", "../active_cadence/audit.json"]
    out = dict(hashes=source_hashes(HOME, files), laws=transfer, disclosures=partial)
    seal("transfer.json", out, write)
    return out

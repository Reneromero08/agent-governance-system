"""Recreate the anonymous instruments and independently follow the recipient in both studies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from hashlib import sha256
from itertools import combinations
import json
from random import Random

from audit_states import (KERNELS, RULES, ALL, audit_costs, audit_joint, history, packet_for,
                          verify_fit)
from tapes import HOME, blocks, check_file, encode, journal, read, require, source_hashes


def local(s, i, side):
    g = Random(4700000000+1000*s+2*i+side)
    return g.sample(range(16), 16), g.getrandbits(16)


def bit(r, h, site):
    source = 16*(h//32)+(site ^ (h//2 % 16))
    return (r["public"] >> source ^ h) & 1


def column(r, site, names):
    return sum(1 << names[h] for h in RULES if bit(r, h, site))


def reject(r, site, rule, names):
    return column(r, site, names) ^ (ALL*bit(r, rule, site))


def labels(s, side):
    return Random(4600000000+2*s+side).sample(range(96), 96)


def true_rule(r):
    hits = [h for h in RULES if all(bit(r, h, j) == (r["truth"][0] >> j & 1) for j in range(16))]
    require(len(hits) == 1, "Ambiguous physical rule")
    return hits[0]


def registration(s, rows, paid, fitted, a, b):
    zero = true_rule(rows[0])
    for side, names in enumerate((a, b)):
        for i, r in enumerate(rows[:4]):
            sites, flips = local(s, i, side)
            table = [column(r, j, names) ^ (ALL*(flips >> u & 1)) for u, j in enumerate(sites)]
            require(table == paid["boards"][side][i], "Changed public instrument")
    for i, r in enumerate(rows[:2]):
        q = r["q"]
        readings = [reject(r, q, zero, a), reject(r, q, zero, b),
                    reject(r, q ^ 1, zero, b), reject(r, q ^ 1, zero ^ 2, b)]
        require(readings == paid["shared"][i], "Changed shared signs")
    require(fitted["unanchored"] == [32]*3, "Wrong orbit sizes")
    # Check the proposed maps on physical rows rather than matching profiles.
    r = rows[0]
    flip = bit(r, zero, r["q"]) ^ bit(r, zero, r["q"] ^ 1)
    for case, offset in (("honest", 0), ("single", 2+flip), ("coherent", 2)):
        entry = fitted["links"][case]
        require(entry["accepted"] == (case != "single") and
                all(entry["mapping"][a[h]] == b[h ^ offset] for h in RULES), "Wrong proposed alignment")


def calibration(rows, paid, fitted, names, side):
    observed = []
    for r in rows[4:64]:
        j = r["q"] ^ (side*7)
        y = r["truth"][1] >> j & 1
        observed.append(column(r, j, names) ^ (ALL*y))
    return verify_fit(observed, paid["data"][side], fitted["fits"][side], side)


def control(s, rows, proofs, rule):
    for (short, long), proof in zip(combinations((3, 5, 7, 9), 2), proofs, strict=True):
        require([proof[k] for k in ("stream", "short", "long", "memory", "rival")] ==
                [s, short, long, rule, rule ^ 2], "Control identity")
        pair = [[reject(r, choices[j], rule, RULES) for r, choices in
                 zip(rows[64:74], proof["sites"], strict=True)] for j in range(2)]
        require([i for i, (x, y) in enumerate(proof["sites"]) if x != y] == [9-short],
                "Invalid intervention")
        require(pair[0][-short:] == pair[1][-short:], "Short memory could distinguish control")
        pools = [sum(1 << h for h, w in enumerate(history(p[-long:])) if not w) for p in pair]
        require(pools == proof["long_pools"] and pools[0] != pools[1], "Empty long control")


def prepare(s, rows, start, rule, a, b):
    past = [[reject(r, r["q"], rule, names) for r in rows[start:start+10]] for names in (a, b)]
    panels = []
    for r in rows[start+10:start+14]:
        sites, flips = local(s, r["i"], 1)
        cols = [column(r, j, b) ^ (ALL*(flips >> i & 1)) for i, j in enumerate(sites)]
        panels.append(cols)
    return past, panels


def path(past, panels, active, kernel):
    # Work in terms of the lagged sets of surviving rows. Decode the
    # observed sign from the active physical row in each candidate column.
    sets = [ALL ^ bad for bad in reversed(past)]
    trace = []
    for step in range(5):
        mask, pool = 0, ALL
        for i, members in enumerate(sets[:10]):
            if kernel is None:
                if i == 9 or (pool & members).bit_count() < 2:
                    break
            elif not kernel >> i & 1:
                continue
            mask |= 1 << i
            pool &= members
        if step == 4:
            trace.append([mask, pool])
            break
        cols = panels[step]
        j = max(range(16), key=lambda j: (pool & cols[j]).bit_count() * (pool & ~cols[j]).bit_count())
        y = cols[j] >> active & 1
        sets.insert(0, cols[j] if y else ALL ^ cols[j])
        trace.append([mask, pool, j, y])
    return trace


def earlier(past, panels, active, kernel):
    raw = path(past, panels, active, kernel)
    return [[row[1] for row in raw], [row[2:] for row in raw[:-1]]]


def first(s, rows, rule, a, b, fits, log):
    control(s, rows, log["proofs"], rule)
    (u, v), panels = prepare(s, rows, 64, rule, a, b)
    require(log["preparation"] == u, "Wrong preparation")
    expected = {}
    words = history(u)
    for i, (name, k) in enumerate(KERNELS.items()):
        aligned, plain = [[earlier(p, panels, b[truth], k) for truth in (rule, rule ^ 2)] for p in (v, u)]
        require(aligned == log["full"][name], "Incorrect full-history reader")
        if fits[1][i] is None:
            continue
        for source, kernel in KERNELS.items():
            expected[source+"-"+name] = dict(packet=packet_for(words, kernel, k), mapped=aligned, raw=plain)
    require(expected == log["messages"], "Wrong packet or adaptive action in original transfer")
    return 2*len(expected), sum(x == y for d in expected.values()
                               for x, y in zip(d["raw"], d["mapped"], strict=True))


def later(s, rows, rule, a, b, classes, masks, msg, logs):
    (u, v), panels = prepare(s, rows, 78, rule, a, b)
    bits = "".join(format(classes[w], "05b") for w in reversed(history(u)))
    require(msg == dict(s=s, packet=int(bits, 2).to_bytes(60, "little").hex()), "Wrong joint packet")
    changes = []
    for truth in (rule, rule ^ 2):
        target = b[truth]
        fixed = [path(v, panels, target, k) for k in masks]
        adaptive = path(v, panels, target, None)
        record = dict(s=s, shift=rule != truth, adaptive=adaptive, fixed_sha256=sha256(journal(fixed)).hexdigest())
        require(next(logs) == record, "Different late decision or mask")
        changes.append(sum(adaptive[i][0] != adaptive[i-1][0] for i in range(1, 4)))
    return changes


def lines(name):
    return map(json.loads, (HOME/(name+".jsonl")).read_bytes().splitlines())


def audit(write=False):
    audit_costs()
    classes, late = audit_joint(), read("late.json")
    logs, refused, changes, total, raw = lines("late"), [], [], 0, 0
    entries = zip(blocks(), lines("calibration"), lines("fits"), lines("handoffs"), lines("messages"), strict=True)
    for (s, rows), paid, fit, log, packet in entries:
        require(all(len(r["zero"]) == 64 and 0 <= min(r["zero"]) and max(r["zero"]) <= 112
                    for r in rows), "Ambiguous panel")
        require(log["s"] == s and all(log["alignment"].values()), "Out of order or failed control")
        a, b = labels(s, 0), labels(s, 1)
        rule = true_rule(rows[16])
        registration(s, rows, paid, fit, a, b)
        for side, mapping in enumerate((a, b)):
            for kernel, absent in calibration(rows, paid, fit, mapping, side):
                refused.append(dict(stream=s, side=side, kernel=kernel, missing=absent))
        n, bad = first(s, rows, rule, a, b, fit["fits"], log)
        total += n
        raw += bad
        changes.extend(later(s, rows, rule, a, b, classes, late["supported"], packet, logs))
    require(next(logs, None) is None, "Extra trace")
    results = read("results.json")
    require(len(refused) == 480-results["eligible_fits"] and all(x["side"] == 1 for x in refused),
            "Wrong refusal count")
    require(total == results["transfer"]["mapped"] == results["transfer"]["paths"] and
            raw == results["transfer"].get("raw", 0), "Original score mismatch")
    require(len(changes)*(len(late["supported"])+1) == late["exact"] and sum(changes) == late["switches"]
            and sum(bool(c) for c in changes) == late["switched_paths"], "Later score mismatch")
    hashes = source_hashes(HOME, ["audit_states.py", "audit_memory.py", "late.json"])
    summary = dict(hashes=hashes, paths=total, raw=raw, late=late["exact"],
                   changes=sum(changes), missing_boundaries=refused)
    check_file("audit.json", encode(summary), write)
    print("Independent replay", total, "mapped", raw, "raw", late["exact"], "late", len(refused), "refusals")

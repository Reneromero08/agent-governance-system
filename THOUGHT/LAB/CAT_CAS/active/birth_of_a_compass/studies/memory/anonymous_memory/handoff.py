"""Audit the blinded fit and transfer a finite predictive state through a learned mapping.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from collections import Counter
from itertools import combinations
import json

from tapes import (HOME, blocks, check_file, digest, encode, journal, plan, public, purchase,
                   read, require, source_hashes)
from calibration import FILTERS, View, decode, row_names, visible_pool
from observers import (ALL, FULL, RULES, WIDTH, balance, dictionary, machine, pack, pool,
                       transition, unpack, words_from)

PIN = "177e0cb645de8679e9ffa02dfb9ccba7176a97f08eb3c082a32cf04d76a68c51"


def frozen():
    record = read("fit.json")
    require(digest("fit.json") == PIN and source_hashes(HOME, record["hashes"]) == record["hashes"],
            "Calibration changed")
    return map(json.loads, (HOME/"fits.jsonl").read_bytes().splitlines())


def evaluate_map(s, rows, result):
    a, b = row_names(s, 0), row_names(s, 1)
    # For every global signed translation check indistinguishability on
    # every public board before using the first matched purchase.
    for row in rows[:4]:
        words = public(row)
        shifted = [[sum(((w >> (j ^ g)) & 1) << j for j in range(16)) for w in words] for g in range(16)]
        for v in range(32):
            polarity = 65535*(v & 1)
            require(all(words[h ^ v] == shifted[v//2][h] ^ polarity for h in RULES), "No public symmetry")
    def chart(v):
        link = [None]*96
        for h in RULES:
            link[a[h]] = b[h ^ v]
        return link
    q, hidden = rows[0]["q"], rows[0]["truth"][0]
    flip = (hidden >> q ^ hidden >> (q ^ 1)) & 1
    trial = result["links"]
    return dict(three_orbits=result["unanchored"] == [32, 32, 32],
                honest=trial["honest"]["mapping"] == chart(0) and trial["honest"]["accepted"],
                crossed=trial["single"]["mapping"] == chart(2+flip),
                rejected=not trial["single"]["accepted"],
                coherent=trial["coherent"]["accepted"] and trial["coherent"]["mapping"] == chart(2))


def test_table(fit, kernel):
    output, states = fit
    require(tuple(int(not (w & kernel)) for w in range(FULL+1)) == output, "Unobserved word error")
    machine(fit)
    return len(set(states))


def example(s, rows, a, b, memory):
    """Two physically available preparations with equal whole short message."""
    k, m = (1 << a)-1, (1 << b)-1
    rival = memory ^ 2
    left, right, sites = [], [], []
    for step, row in enumerate(rows[64:74]):
        words = public(row)
        same = next(j for j in range(16) if not ((words[memory] ^ words[rival]) >> j & 1))
        other = (next(j for j in range(16) if (words[memory] ^ words[rival]) >> j & 1)
                 if step == WIDTH-1-a else same)
        sites.append([same, other])
        for target, j in ((left, same), (right, other)):
            bit = purchase(row, words[memory], j)
            target.append(sum(1 << h for h in RULES if (words[h] >> j & 1) != bit))
    require(left[-a:] == right[-a:] and visible_pool(left, k) == visible_pool(right, k), "Short mismatch")
    long = [visible_pool(v, m) for v in (left, right)]
    require((long[0] ^ long[1]) >> rival & 1, "Control not separating")
    return dict(stream=s, short=a, long=b, memory=memory, rival=rival, sites=sites, long_pools=long)


def receiver(state, engine, panels, truth):
    """No preparation, schedule, source labels or future answer enters a selection."""
    pools, buys = [pool(state, engine)], []
    for panel, word in zip(panels, truth, strict=True):
        site = balance(pools[-1], panel.table)
        y = panel.buy(word, site)
        state = transition(state, engine, panel.table[site] ^ (ALL if y else 0))
        pools.append(pool(state, engine))
        buys.append((site, y))
    return [pools, buys]


def full(log, kernel, panels, truth):
    history = log[:]
    pools, buys = [visible_pool(history, kernel)], []
    for panel, word in zip(panels, truth, strict=True):
        j = balance(pools[-1], panel.table)
        y = panel.buy(word, j)
        history = history[1:]+[panel.table[j] ^ (ALL if y else 0)]
        pools.append(visible_pool(history, kernel))
        buys.append((j, y))
    return [pools, buys]


def one(s, records, fitted, comparisons, state_counts, agreements, proofs):
    valid = evaluate_map(s, records, fitted)
    actual = plan(s)["b"]
    decoded = [{name: decode(fit) for name, fit in zip(FILTERS, side, strict=True)}
               for side in fitted["fits"]]
    for name, kernel in FILTERS.items():
        a, b = [v[name] for v in decoded]
        for setting in (a, b):
            if setting is not None:
                state_counts[name].add(test_table(setting, kernel))
        if a is not None and b is not None:
            require(a == b, "Two complete fits disagree")
            agreements[name] += 1
    control = [example(s, records, short, long, actual) for short, long in combinations((3, 5, 7, 9), 2)]
    out = dict(s=s, alignment=valid, proofs=control, messages={})
    if not fitted["links"]["honest"]["accepted"]:
        return out
    change = fitted["links"]["honest"]["mapping"]
    preparation, target_history = [], []
    for row in records[64:74]:
        words = public(row)
        j = row["q"]
        y = words[actual] >> j & 1
        a = View(s, 0, row, words)
        preparation.append(a.mismatches(words[actual], j))
        b = row_names(s, 1)
        target_history.append(sum(1 << b[h] for h in RULES if (words[h] >> j & 1) != y))
    out["preparation"] = preparation
    histories = words_from(preparation)
    boards = [public(r) for r in records[74:78]]
    panels = [View(s, 1, r, w) for r, w in zip(records[74:78], boards, strict=True)]
    worlds = [[w[h] for w in boards] for h in (actual, actual ^ 2)]
    references = {k: [full(target_history, v, panels, truth) for truth in worlds] for k, v in FILTERS.items()}
    out["full"] = references
    for first, src in decoded[0].items():
        if src is None:
            continue
        for second, dst in decoded[1].items():
            if dst is None:
                continue
            name = first+"-"+second
            options, bits, witness = dictionary(src, dst)
            if witness:
                u, v = witness
                require(src[1][u] == src[1][v] and dst[1][u] != dst[1][v], "Invalid counterexample")
            evidence = dict(extra=bits, max_choices=max(map(len, options)), witness=witness,
                            base=(len(options)-1).bit_length())
            require(proofs.setdefault(name, evidence) == evidence, "Different transport cost")
            packet = pack(histories, src, dst)
            transferred = unpack(packet, src, dst, change)
            baseline = unpack(packet, src, dst, list(RULES))
            engine = machine(dst)
            paths = [receiver(transferred, engine, panels, truth) for truth in worlds]
            raw = [receiver(baseline, engine, panels, truth) for truth in worlds]
            out["messages"][name] = dict(packet=packet.hex(), mapped=paths, raw=raw)
            stats = comparisons[name]
            for i, reference in enumerate(references[second]):
                stats["paths"] += 1
                stats["mapped"] += int(paths[i] == reference)
                stats["raw"] += int(raw[i] == reference)
                stats["unseen_shift"] += int(i and paths[i] == reference)
    return out


def run(write=False):
    outcomes = []
    comparisons = {a+"-"+b: Counter() for a in FILTERS for b in FILTERS}
    agreements, alignment, proofs = Counter(), Counter(), {}
    state_counts = {name: set() for name in FILTERS}
    for (s, rows), fitted in zip(blocks(), frozen(), strict=True):
        entry = one(s, rows, fitted, comparisons, state_counts, agreements, proofs)
        alignment.update(entry["alignment"])
        outcomes.append(entry)
    check_file("handoffs.jsonl", journal(outcomes), write)
    summary = sum(comparisons.values(), Counter())
    eligible = sum(agreements.values())
    states = {name: sorted(v) for name, v in state_counts.items()}
    criteria = dict(recovery=alignment["honest"] == alignment["rejected"] == 96,
                    discovery=all(agreements[name] >= 72 for name in FILTERS),
                    handoff=summary["paths"] == summary["mapped"] > summary["raw"])
    calibration = read("fit.json")
    hashes = source_hashes(HOME, ["fit.json", "handoff.py", "handoffs.jsonl"])
    result = dict(hashes=hashes, alignment=alignment, joint=agreements, states=states,
                  comparisons=comparisons, transfer=summary, transport=proofs, criteria=criteria,
                  eligible_fits=eligible, fitted=calibration["coverage"], possible_paths=96*25*2,
                  witnesses=6*len(outcomes))
    check_file("results.json", encode(result), write)
    print("Alignment", alignment, "states", states, "joint", agreements)
    print("Transfer", summary, "criteria", criteria)
    print("Extra bits per label", {name: v["extra"] for name, v in proofs.items()})
    return result

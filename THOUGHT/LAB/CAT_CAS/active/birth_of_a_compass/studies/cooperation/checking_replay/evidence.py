"""Independently reconstruct purchases and enumerate the consistent populations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from collections import Counter
from functools import cache
from itertools import groupby, permutations
from math import prod

from wiring import (HOME, N, POPULATIONS, check, coordinates, encode, library, lines, read,
                    seal, source_hashes)
from policy_dp import ROOT, UNIT, solver
from trace_audit import target

NAMES = list(permutations(range(3)))
BASES = [(a, b, c) for a, b, c in permutations(range(1, 8), 3) if c != a ^ b]
ALL = (1 << 70)-1
POSITIVE = sum(1 << i for i, w in enumerate(POPULATIONS) if {1, 2, 4} <= set(w))


def physical():
    result = {}
    for mid in range(256):
        if mid.bit_count() != 4:
            continue
        row = []
        for action in (15, 51, 85):
            lost = 0
            for path in range(8):
                live = [j for j in range(8) if action >> j & 1 == path & 1
                        and mid >> j & 1 == path >> 1 & 1]
                def imbalance(c):
                    return abs(sum(1 if c & (1 << j) else -1 for j in live))
                last = min((15, 51, 85), key=imbalance)
                if not any(last >> j & 1 == path >> 2 for j in live):
                    lost += 1 << path
            row.append(lost)
        result[mid] = row
    check(result == library()[0], "Different physical loss table")
    return result


@cache
def pull(loss, basis, origin):
    a, b, c = BASES[basis]
    indices = [origin ^ x ^ y ^ z for z in (0, c) for y in (0, b) for x in (0, a)]
    return sum(((loss >> path) & 1) << k for k, path in enumerate(indices))


@cache
def images(loss):
    return set(pull(loss, i, b) for i in range(168) for b in range(8))


@cache
def counts(loss, queries, moving):
    masks = images(loss)
    if moving:
        return prod(sum(m & packet == reply for m in masks) for packet, reply in queries)
    return sum(all(m & packet == reply for packet, reply in queries) for m in masks)


@cache
def compatible(panel, moving):
    masks, groups = library()
    admissible = 0
    for x, mids in enumerate(groups):
        if any(all(counts(m, qs, moving) for m, qs in zip(masks[mid], panel)) for mid in mids):
            admissible |= 1 << x
    return admissible


@cache
def covers(profiles):
    return sum(1 << j for j, support in enumerate(POPULATIONS) if any(profiles >> x & 1 for x in support))


def compressed(panel):
    exceptional = [7 ^ (1 << i) for i, qs in enumerate(panel) for _, hit in qs if hit.bit_count() >= 3]
    if exceptional:
        return 1 << exceptional[0], exceptional[0]
    failed = sum(1 << i for i, qs in enumerate(panel) if any(hit for _, hit in qs))
    return sum(1 << x for x in range(8) if not x & failed), 0 if failed == 7 else None


def trace(record, regime, arm, trial, masks, meter):
    answer, cost, warnings, raw = record
    stream = list(zip(*[iter(bytes.fromhex(raw))]*4, strict=True))
    width = 7 if arm == "seven" else 4
    check(len(stream)*width == cost <= 288 and answer in (0, 1, None), "Budget or answer")
    meter["attempts"] += cost
    meter["purchases"] += len(stream)
    meter["runs"] += 1
    possible = ALL
    required = set()
    moving = regime == "moving"
    for t, (idx, steps) in enumerate(groupby(stream, key=lambda s: s[0])):
        check(idx == t, "Skipped panel")
        r = trial[t]
        qs = [[], [], []]
        last = None
        for _, i, menu, reply in steps:
            check(i < 3 and menu.bit_count() == width and all(not menu & p for p, _ in qs[i]),
                  "Bad or repeated command")
            second = bool(qs[i])
            j = 3*int(moving and second)+i
            shared = regime == "shared" or (regime == "switch" and t < 3)
            physical_loss = masks[r[0]][NAMES[r[1]][i]]
            bad = pull(physical_loss, r[2 if shared else 2+j], r[8+j])
            check(reply == bad & menu, "Response mismatch")
            if second and last != i:
                meter["delayed"] += 1
            last = i
            qs[i].append((menu, reply))
        panel = tuple(map(tuple, qs))
        legal = compatible(panel, moving)
        check(legal, "Impossible panel")
        possible &= covers(legal)
        if moving and width == 4:
            compact, forced = compressed(panel)
            check(compact == legal, "Compact explanation failed")
            if forced is not None:
                required.add(forced)
    check(possible != 0, "Empty support family")
    yes, no = bool(possible & POSITIVE), bool(possible & (ALL ^ POSITIVE))
    if moving and width == 4:
        check(no and yes == (len(required) < 2), "Moving certificate disagrees")
    if answer is not None:
        forced_answer = (yes and not no) if answer else (no and not yes)
        if forced_answer:
            meter["certified"] += 1
        else:
            meter["uncertified"] += 1
            check(arm == "local" or (moving and width == 4 and arm != "cautious"), "Unsound decision")
    if arm == "cautious":
        check(answer == (None if yes else 0), "Missed definite decision")
    if arm in ("flexible", "immediate") and warnings:
        check(moving and answer is None, "Wrong alarm")


def logs():
    data, receipt = coordinates()
    meta = read("draws.json")
    check(receipt == meta["receipt"], "Different borrowed bytes")
    tally = {k: {a: Counter() for a in v} for k, v in meta["arms"].items()}
    masks = physical()
    for j, (item, trial) in enumerate(zip(lines("purchases.jsonl"), data, strict=True)):
        idx, *runs = item
        check(idx == j < N, "Missing block")
        board = trial.tolist()
        for r in board:
            x = sum((v == 0) << k for k, v in enumerate(masks[r[0]]))
            check(x in POPULATIONS[j % 70] and r[1] == board[0][1], "Support mismatch")
        for k, records in zip(meta["regimes"], runs, strict=True):
            for arm, record in zip(meta["arms"][k], records, strict=True):
                trace(record, k, arm, board, masks, tally[k][arm])
    return tally


@cache
def ways(panel):
    # Count admissible charts for each physical realization. All
    # type orbits divide 28, so a common normalization suffices.
    masks, groups = library()
    totals = []
    for mids in groups:
        mass = 0
        for mid in mids:
            mass += prod(counts(m, qs, False)*(28//len(images(m))) for m, qs in zip(masks[mid], panel))
        check((mass*5) % len(mids) == 0, "Noninteger mass")
        totals.append(mass*5//len(mids))
    return tuple(totals)


def trees():
    meter = Counter()

    def walk(state, panel, multiplier):
        mass, cost, node = solve(state)
        law = ways(panel)
        expected = sum(sum(law[x] for x in s) for s in worlds)*multiplier
        check(expected == mass > 0, "Wrong physical probability")
        legal = {target(known, x) for x, v in enumerate(law) if v}
        if isinstance(node, int):
            check(legal == {{8: -2, 9: -3, 10: -1}.get(node, node)} and cost == 0, "Unsafe leaf")
            meter["leaves"] += 1
            return 0
        check(len(legal) > 1, "Wasted query")
        i, menu, branches = node
        check(menu.bit_count() == 4 and not any(p & menu for p, _ in panel[i]), "Bad tree")
        groups = {}
        for reply in range(256):
            if reply & menu != reply:
                continue
            child = panel[:i]+(panel[i]+((menu, reply),),)+panel[i+1:]
            if any(ways(child)):
                groups.setdefault(reply.bit_count(), []).append(child)
        check(set(groups) == set(branches), "Wrong branch count")
        total = mass
        for count, children in groups.items():
            # After a first packet all same-count replies are exchangeable.
                # For complements count alone determines the loss type.
                # Some exact replies can be impossible.
            laws = [ways(c) for c in children]
            if not panel[i]:
                check(len(set(laws)) == 1, "Lost location information")
                total += walk(branches[count], children[0], multiplier*len(children))
            else:
                # Aggregate all replies. A completed action is never queried again.
                both = panel[:i]+(((255, (children[0][i][0][1] | children[0][i][1][1])),),)+panel[i+1:]
                check(len(set(laws)) == 1 and ways(both) == laws[0], "Nonuniform completion")
                total += walk(branches[count], both, multiplier*len(children))
        check(total == cost, "Wrong price")
        meter["decisions"] += 1
        return total

    for key in read("geometry.json")["costs"]["transitions"]:
        seen = int(key)
        known = tuple(x for x in range(8) if seen >> x & 1)
        worlds = [s for s in POPULATIONS if set(known) <= set(s)]
        for immediate in (True, False):
            solve = solver(seen, immediate)
            check(solve(ROOT)[0] == len(worlds)*4*UNIT, "Root mass")
            walk(ROOT, ((), (), ()), 1)
            meter["trees"] += 1
    check(meter["trees"] == 84, "Missing histories")
    return meter


def report(write=False):
    meter = trees()
    tally = logs()
    hashes = source_hashes(HOME, ["results.json", "geometry.json", "evidence.py"])
    record = dict(hashes=hashes, policy=meter, runs=tally)
    seal("audit.json", encode(record), write)
    print("Rebuilt", dict(meter), sum(t["purchases"] for v in tally.values() for t in v.values()), "purchases")

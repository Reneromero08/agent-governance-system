"""Reconstruct physical responses, charges, possible worlds and use of incomplete evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations

from possibilities import (HOME, NO, YES, check, digest, encode, lines, read, seal, source_hashes)
from trials import GENERATORS, N, draw
from deadline_trials import DESIGNS, SEEDS, fresh
from evidence import physical as balanced_masks

LOCK = {"fresh.json": "22118912a70cfea293f096bb641f935efb85c0cfa739c3074b34e9fbffaad3b4",
        "results.json": "d1be8c6c987421ced5494cb64121505226167dfd7bdd32a299c5836952b07830"}

NAMES = list(permutations(range(3)))
BASES = [(a, b, c) for a, b, c in permutations(range(1, 8), 3) if a ^ b != c]
POPS = [set(s) for s in combinations(range(8), 4)]
EVERY = (1 << len(POPS))-1
POS = sum(1 << i for i, w in enumerate(POPS) if {1, 2, 4} <= w)
NEG = EVERY ^ POS
WITH = [sum(1 << i for i, w in enumerate(POPS) if x in w) for x in range(8)]


def mixed(r):
    return bool(r & NEG and r & POS)


@cache
def family(f):
    return sum(1 << i for i, world in enumerate(POPS) if any(1 << x & f for x in world))


@cache
def space():
    exact = {EVERY}
    for k in (1, 2, 3):
        for selected in combinations(range(8), k):
            r = sum(1 << i for i, w in enumerate(POPS) if set(selected) <= w)
            if mixed(r):
                exact.add(r)
    partial = set()
    for hi in range(8):
        for lo in range(8):
            if not hi & lo:
                f = sum(1 << x for x in range(8) if x & hi == hi and not x & lo)
                partial.update(r & family(f) for r in exact if mixed(r & family(f)))
    check((len(exact), len(partial)) == (42, 303), "Wrong memory model")
    return exact, partial


@cache
def reply(loss, g, s, long):
    a, b, c = BASES[g]
    if not long:
        return loss >> s & 1
    values = [a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c]
    return sum(1 << j for j, delta in enumerate(values, 1) if loss & (1 << (s ^ delta)))


def constrain(face, a, long, failures):
    # Profile addresses with the corresponding action high.
    high = (170, 204, 240)[a]
    if long and failures >= 3:
        return face & (1 << (7 ^ (1 << a)))
    if failures:
        return face & (255-high)
    return face & high if long else face


def trace(trial, masks, w, record, name, meter, run, cases):
    answer, attempts, protected, panels, raw = record
    seq = iter(bytes.fromhex(raw))
    reserve = space()[DESIGNS[name][0]] if name in DESIGNS else None
    current = paid = omniscient = before_last = EVERY
    panel = -1
    cost = locks = 0
    retained = False
    used = 0
    face = 0
    for tag, hits in zip(seq, seq, strict=True):
        if tag & 8:
            if panel >= 0:
                remaining = family(face)
                paid &= remaining
                if reserve is not None:
                    updated = current & remaining
                    check(mixed(updated), "Continued after conclusion")
                    if updated in reserve:
                        if updated not in space()[0] and current != updated:
                            meter["partial_updates"] += 1
                            retained = True
                            cases.setdefault(name+"_partial", [run, panel, face, current, updated])
                        current = updated
            panel += 1
            check(panel < 288, "Panel out of bounds")
            face, used = 255, 0
            row = trial[panel]
            loss = masks[int(row[0])]
            rename = NAMES[int(row[1])]
            profile = sum((loss[v] == 0) << i for i, v in enumerate(rename))
            check(profile in w, "Wrong profile")
            before_last = omniscient
            omniscient &= WITH[profile]
        code = tag & 7
        a, long = divmod(code, 2)
        check(0 <= tag < 16 and panel >= 0 and a < 3 and not used & (1 << code) and
              (long or not used & (2 << code)), "Invalid purchase")
        used |= 1 << code
        expected = reply(loss[rename[a]], int(row[3+code]), int(row[9+code]), long)
        check(expected == hits, "Different physical reply")
        cost += 1+6*long
        locks += long
        face = constrain(face, a, long, hits.bit_count())
        check(face & (1 << profile), "Lost actual profile")
    check((panel+1, cost, locks) == (panels, attempts, protected) and cost <= 288, "Invalid bill")
    check(answer in (None, 0, 1) and paid, "Bad answer")
    if panel >= 0:
        paid &= family(face)
        current &= family(face)
    check(paid and current and paid & current == paid, "Contradictory record")
    if answer is not None:
        opposite = NEG if answer else POS
        check(not paid & opposite, "No certificate in paid evidence")
        if reserve is not None:
            check(not current & opposite, "Unjustified given recorded memory")
        meter["certified"] += 1
    else:
        when = "missing" if mixed(omniscient) else ("last" if mixed(before_last) else "earlier")
        meter[("positive_" if {1, 2, 4} <= w else "negative_")+when] += 1
        if not mixed(paid):
            meter["discarded_conclusion"] += 1
    meter["purchases"] += len(raw)//4
    meter["attempts"] += attempts
    meter["runs"] += 1
    meter["retained_at_least_once"] += int(retained)


def bank(law, second):
    meta = read("fresh.json" if second else "observations.json")
    names = meta["arms"]
    seeds = SEEDS[law] if second else [GENERATORS[law]]
    source = lines(("fresh_" if second else "")+law+".jsonl")
    masks = (balanced_masks() if law == "balanced" else
             {x: [3*(not (x >> i & 1)) for i in range(3)] for x in range(8)})
    values = {arm: Counter() for arm in names}
    examples = {}
    for k, seed in enumerate(seeds):
        raw, receipt = fresh(law, seed) if second else draw(law)
        reference = meta["banks"][law][k] if second else meta["draws"][law]
        check(reference["receipt"] == receipt and reference["seed"] == seed, "Wrong tape")
        weak = simultaneous = 0
        for j, trial in enumerate(raw):
            idx, *group = next(source)
            check(idx == k*N+j and len(group) == len(names), "Different line order")
            row = trial[0].tolist()
            names_now = NAMES[row[1]]
            w = {sum((x >> h & 1) << i for i, h in enumerate(names_now)) for x in POPS[j % 70]}
            check((trial[:, 1:3] == trial[0, 1:3]).all(), "Changing labels or weights")
            for a, label in enumerate(names_now):
                loss = masks[row[0]][label]
                if loss.bit_count() == 2:
                    weak += 1
                    simultaneous += int(bool(loss >> row[9+2*a] & 1) and not (loss >> row[10+2*a] & 1))
            for name, record in zip(names, group, strict=True):
                trace(trial, masks, w, record, name, values[name], idx, examples)
        check(reference["forced"] == dict(weak=weak, short_and_two=simultaneous), "Different seed check")
    check(next(source, None) is None, "Trailing purchases")
    return dict(by_reader=values, examples=examples)


def report(write=False):
    check(POS == YES and NEG == NO and source_hashes(HOME, LOCK) == LOCK, "Different study")
    record = dict(hashes=source_hashes(HOME, [*LOCK, "audit_trials.py"]))
    for name in ("initial", "deadline"):
        record[name] = {k: bank(k, name == "deadline") for k in GENERATORS}
        print(name, sum(row["purchases"] for block in record[name].values()
                        for row in block["by_reader"].values()), "reconstructed purchases", flush=True)
    seal("evidence.json", encode(record), write)
    return record

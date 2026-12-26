"""Independently derive the loss masks, decision leaves, transitions and payments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from functools import cache
from itertools import combinations, permutations

import commands
import transfer

from outcomes import unpack
from search import plan
from source import (HOME, POPULATIONS, REPS, check, digest, encode, library, lines, read,
                    seal, source_hashes)


@cache
def state(known):
    return [set(pop) for pop in POPULATIONS if set(known).issubset(pop)]


@cache
def target(known, x):
    if x in known:
        return -1
    grades = [{1, 2, 4} <= s for s in state(known) if x in s]
    if len(set(grades)) == 1:
        return -3 if grades[0] else -2
    return x


@cache
def tree(known, profiles):
    group = {target(known, x) for x in profiles}
    if len(group) == 1:
        return 0, group.pop()
    weight = sum(len(s.intersection(profiles)) for s in state(known))
    best = None
    for i in range(3):
        zeros = tuple(x for x in profiles if (x >> i & 1) == 0)
        ones = tuple(x for x in profiles if x not in zeros)
        if zeros and ones:
            left, a = tree(known, zeros)
            right, b = tree(known, ones)
            candidate = weight+left+right, (i, a, b)
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best


def validate_trees():
    def canonical(t):
        if isinstance(t, int):
            return {8: -2, 9: -3, 10: -1}.get(t, t)
        return t[0], canonical(t[1]), canonical(t[2])
    count = 0
    for k in range(4):
        for seen in combinations(range(8), k):
            if len({{1, 2, 4} <= s for s in state(seen)}) == 1:
                continue
            cost, code = plan(sum(1 << i for i in seen))
            check((cost, canonical(code)) == tree(seen, tuple(range(8))), "Different decision tree")
            count += 1
    return count


def decode(records, board, arm, honest):
    if isinstance(records, dict):
        ans, cost, total, alarms, tests, trace = [records[k] for k in
               ("answer", "cost", "panels", "alarms", "actions", "trace")]
    else:
        ans, cost, total, alarms, tests, _, trace = records
    seq = bytes.fromhex(trace)
    check(len(seq) == 3*cost and cost <= 72, "Bad charges")
    data = [(a, m, b) for a, m, b in zip(seq[::3], seq[1::3], seq[2::3], strict=True)]
    known = ()
    pos = panel = actions = errors = 0
    expected = None
    stop = False
    while pos < cost:
        active = False
        node = tree(known, tuple(range(8)))[1]
        while isinstance(node, tuple) and pos < cost:
            i, low, high = node
            a, m, hits = data[pos]
            check(a == i and m.bit_count() == 4 and hits == m & board[panel][i], "Incorrect panel result")
            pos += 1
            if pos < cost and data[pos][:2] == (i, 240):
                more = data[pos][2]
                check(m == 15 and more == board[panel][i] & 240, "Wrong second packet")
                hits |= more
                pos += 1
            elif pos == cost == 72 and actions+1 > tests and not (arm == "guard" and hits.bit_count() > 1):
                stop = True
                break
            elif hits.bit_count() > 1 and (arm in ("guard", "unsafe", "carry") or
                                           (arm in ("local", "split") and active)):
                errors += 1
                if arm == "guard":
                    stop = True
                    break
            actions += 1
            if honest:
                check(bool(hits) == bool(board[panel][i]), "Missed weak action")
            node = low if hits else high
            active = active or bool(hits)
        panel += 1
        if stop or isinstance(node, tuple):
            break
        if node in (-2, -3):
            expected = int(node == -3)
            break
        if node != -1:
            known = tuple(sorted((*known, node)))
    check((pos, panel, actions, expected) == (cost, total, tests, ans), "Unjustified answer or stop")
    check(alarms == errors, "Alarm differs")
    check(ans is not None or cost == 72 or stop, "Premature refusal")
    return cost


def audit_bank(local):
    data, receipt = transfer.coordinates() if local else commands.bank()
    name = "transfer" if local else "commands"
    frozen = read("transfer.json" if local else "responses.json")
    check(receipt == frozen["receipt"], "Input restoration changed")
    group = [(a, b, c) for a, b, c in permutations(range(1, 8), 3) if a ^ b ^ c]
    names = list(permutations(range(3)))
    losses = transfer.catalog()[0] if local else [m for _, m in library()]
    arms = transfer.ARMS if local else commands.ARMS[:-1]
    count = packets = 0
    for i, (trial, raw) in enumerate(zip(data, lines(name+".jsonl"), strict=True)):
        support = POPULATIONS[i % 70]
        charts = names[int(trial[0, 7 if local else 17])]
        if local:
            check(raw[0] == i, "Wrong run")
            logs = dict(zip(arms, raw[1:], strict=True))
        else:
            check(raw["index"] == i, "Wrong run")
            logs = raw["records"]
        def tables(change):
            result = []
            for r in trial.tolist():
                true = losses[r[0] if local else support[r[0] % 4]]
                if local:
                    pattern = sum((v == 0) << j for j, v in enumerate(true))
                    check(pattern in support, "Different population")
                row = []
                for a, j in enumerate(charts):
                    chart = r[1+(a if change else 0)] if local else r[16] if change else int(trial[0, 16])
                    x, y, z = group[chart]
                    base = r[(4 if local else 1)+a]
                    ids = [base ^ dx ^ dy ^ dz for dz in (0, z) for dy in (0, y) for dx in (0, x)]
                    row.append(sum(1 << b for b, address in enumerate(ids) if true[j] >> address & 1))
                result.append(row)
            return result
        stable, change = tables(False), tables(True)
        for arm in arms:
            varies = (arm == "split") if local else arm in ("unsafe", "guard")
            honest = arm in ("local", "early") if local else not varies
            packets += decode(logs[arm], change if varies else stable, arm, honest)
            count += 1
        if not local:
            for t, (menu, outcome) in enumerate(unpack(logs["independent"][2])):
                row = trial[t].tolist()
                actual = losses[support[row[0] % 4]]
                for a in range(3):
                    if menu >> a & 1:
                        hits = any(actual[charts[a]] >> c & 1 for c in row[4+4*a:8+4*a])
                        check(hits == bool(outcome >> a & 1), "Bad independent attempt")
    check(count == len(arms)*70*REPS, "Incomplete audit")
    return dict(runs=count, packets=packets)


def verify(write=False):
    record = dict(hashes=source_hashes(HOME, ["geometry.json", "trace_audit.py"]), trees=validate_trees(),
                  interventions=audit_bank(False), transfer=audit_bank(True))
    seal("verified.json", encode(record), write)
    print("Verified", record, digest("verified.json"), flush=True)

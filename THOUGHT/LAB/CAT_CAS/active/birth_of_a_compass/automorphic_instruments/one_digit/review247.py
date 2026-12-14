"""Hidden pair counterexample and audit for Study 247.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh review247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from hashlib import sha256
import json

from blind246 import discover as old_discover
from blind247 import build_tree, discover, subsets
from bound235 import pins
from learn246 import projected
from learn247 import actual, sample, sockets
from peel227 import encoded, mode, save
from train245 import shuffle


def request_mask(positions, req):
    return sum(1 << positions[j] for j in range(4) if req >> j & 1)


def physical(world, request, row):
    if world == "catalyst":
        # The spare alone does nothing. Spare plus X, with Y and P absent,
        # completes all three removals: a conjunctive pair catalyst.
        return 7 if request == 9 else (request & 7)
    return actual(world, request, row)


def run_new(world, truth, layout):
    positions = sockets(layout)
    n = len(layout)
    initial = [row[0] for row in truth]
    log = []

    def reply(i, mask):
        req = projected(mask, positions)
        return bool(truth[i][physical(world, req, i)])

    def ask(i, mask):
        value = reply(i, mask)
        log.append([i, mask, int(value)])
        return value

    record = discover(n, initial, ask)
    if record["trace"] != log:
        raise RuntimeError("Trace accounting changed")
    paid = {(i, 0): bool(value) for i, value in enumerate(initial)}
    for i, mask, value in record["trace"]:
        paid[i, mask] = bool(value)
    actions = record["actions"]
    active = sum(1 << a for a in actions)
    masks = sorted(subsets(active))
    unresolved = [i for i, value in enumerate(initial) if not value]
    complete = all((i, mask) in paid for i in unresolved for mask in masks)
    support = {}
    for a in actions:
        bit = 1 << a
        for (i, mask), value in sorted(paid.items()):
            if not mask & bit and (i, mask | bit) in paid and paid[i, mask | bit] != value:
                support[a] = [i, mask, mask | bit, int(value)]
                break
    return record, paid, complete, support, positions, reply


def run_old(world, truth, layout):
    # Fair comparison requires both teachers to implement the fourth socket.
    positions = sockets(layout)
    initial = [row[0] for row in truth]

    def ask(i, mask):
        req = projected(mask, positions)
        return bool(truth[i][physical(world, req, i)])

    return old_discover(len(layout), initial, ask)


def evaluate(tree, positions, unresolved, reply):
    statuses = Counter()
    errors = []
    for i in unresolved:
        node = tree
        while "ask" in node:
            mask = node["ask"]
            node = node["yes"] if reply(i, mask) else node["no"]
        answer = node["recommend"]
        row = [reply(i, request_mask(positions, req)) for req in range(16)]
        optimum = min((req.bit_count() for req, value in enumerate(row) if value), default=None)
        if answer is None:
            status = "unavailable" if optimum is None else "missed"
        elif not row[projected(answer, positions)]:
            status = "failed"
        elif answer.bit_count() == optimum:
            status = "optimal"
        else:
            status = "wasteful"
        statuses[status] += 1
        if status not in ("optimal", "unavailable"):
            errors.append(dict(row=i, status=status, answer=answer,
                               answer_size=answer.bit_count() if answer is not None else None,
                               optimum_size=optimum))
    return statuses, errors


def signatures(paid, truth, layout):
    n = len(layout)
    universe = (1 << n) - 1
    initial_masks = [universe]
    for a in range(n):
        initial_masks.append(1 << a)
        initial_masks.append(universe ^ (1 << a))
    initial = [row[0] for row in truth]
    unresolved = [i for i, value in enumerate(initial) if not value]
    seen = set()
    reps = []
    for i in unresolved:
        sig = tuple((mask, paid[i, mask]) for mask in initial_masks)
        if sig not in seen:
            seen.add(sig)
            reps.append(i)
    return reps, unresolved


def witnessed(observations):
    found = set()
    for seen in observations:
        for mask, value in seen.items():
            bits = mask
            while bits:
                bit = bits & -bits
                other = mask ^ bit
                if other in seen and seen[other] != value:
                    found.add(bit.bit_length() - 1)
                bits ^= bit
    return sorted(found)


def audit_and_improve(positions, truth, layout, paid, reply):
    n = len(layout)
    reps, unresolved = signatures(paid, truth, layout)
    pairs = [(1 << a) | (1 << b) for a in range(n) for b in range(a + 1, n)]
    audit_extra = [(r, mask) for r in reps for mask in pairs if (r, mask) not in paid]
    observations = [dict() for _ in truth]
    for (i, mask), value in paid.items():
        observations[i][mask] = value
    for r, mask in audit_extra:
        observations[r][mask] = reply(r, mask)
    actions_after = witnessed(observations)
    # Only the grading witness uses the hidden socket number.
    spare = positions[3]
    bit = 1 << spare
    witness = None
    for r in unresolved:
        for mask, value in sorted(observations[r].items()):
            other = mask ^ bit
            if mask & bit and other in observations[r] and observations[r][other] != value:
                witness = dict(row=r, mask=mask, neighbor=other,
                               value=int(value), neighbor_value=int(observations[r][other]))
                break
        if witness is not None:
            break

    active = sum(1 << a for a in actions_after)
    probes = sorted(m for m in subsets(active) if m)
    missing = []
    for r in unresolved:
        for mask in probes:
            if mask not in observations[r]:
                observations[r][mask] = reply(r, mask)
                missing.append((r, mask))
    vectors = []
    choices = []
    freq = []
    index = {}
    for r in unresolved:
        vec = tuple(bool(observations[r][mask]) for mask in probes)
        if vec in index:
            freq[index[vec]] += 1
            continue
        index[vec] = len(vectors)
        vectors.append(vec)
        working = [mask for mask, value in zip(probes, vec) if value]
        if working:
            size = min(mask.bit_count() for mask in working)
            choices.append(frozenset(mask for mask in working if mask.bit_count() == size))
        else:
            choices.append(frozenset([None]))
        freq.append(1)
    tree = build_tree(probes, vectors, choices, freq)
    statuses, errors = evaluate(tree, positions, unresolved, reply)
    return dict(warning_signatures=len(reps), representatives=reps,
                extra_replies=len(audit_extra), actions_after=actions_after,
                hidden_witness=witness, profile_extra_replies=len(missing),
                extra_total=len(audit_extra) + len(missing),
                improved_statuses=dict(sorted(statuses.items())),
                improved_errors=errors)


def run():
    truth, layout, wave, tape = sample()
    positions = sockets(layout)
    initial = [row[0] for row in truth]
    unresolved = [i for i, value in enumerate(initial) if not value]

    clean, _, _, _, _, _ = run_new("clean", truth, layout)
    record, paid, complete, support, positions, reply = run_new("catalyst", truth, layout)
    actions = record["actions"]
    spare = positions[3]

    changed_rows = []
    reversal_rows = []
    columns = [set() for _ in range(16)]
    for i in unresolved:
        clean_values = [bool(truth[i][req & 7]) for req in range(16)]
        values = [bool(truth[i][physical("catalyst", req, i)]) for req in range(16)]
        if clean_values != values:
            changed_rows.append(i)
        reversal = any(values[req] and not values[req | (1 << b)]
                       for req in range(16) for b in range(4) if not req >> b & 1)
        if reversal:
            reversal_rows.append(i)
        for req, value in enumerate(values):
            if value:
                columns[req].add(i)
    true_crossing = any(columns[a] - columns[b] and columns[b] - columns[a]
                        for a in range(16) for b in range(a + 1, 16))
    changed_positions = len(changed_rows) * (1 << (len(layout) - 4))

    statuses, errors = evaluate(record["tree"], positions, unresolved, reply)
    old = run_old("catalyst", truth, layout)
    old_clean = run_old("clean", truth, layout)
    audit = audit_and_improve(positions, truth, layout, paid, reply)
    check = Counter()
    for j in range(16):
        wiring = shuffle(layout, "review/layout/%d" % j)
        normal = run_new("clean", truth, wiring)[0]
        test, seen, _, _, pos, respond = run_new("catalyst", truth, wiring)
        status, _ = evaluate(test["tree"], pos, unresolved, respond)
        extra = audit_and_improve(pos, truth, wiring, seen, respond)
        check["missing_spare"] += pos[3] not in test["actions"]
        check["two_wasteful"] += status["wasteful"] == 2
        check["no_reversal_reported"] += test["reversal"] is None
        check["identical_trace"] += test["trace"] == normal["trace"]
        check["full_recovery"] += extra["improved_statuses"] == {"optimal": len(unresolved)}
    result = dict(
        inputs=pins("review247.py", "blind246.py", "blind247.py", "learn247.py", "learn246.py"),
        shuffles=dict(trials=16, **check),
        sample=dict(rows=len(truth), warnings=len(unresolved), clear=len(truth) - len(unresolved),
                    layout=layout, sockets=positions, wave=wave, tape=tape,
                    truth_sha256=sha256(json.dumps([list(row) for row in truth],
                                                   separators=(",", ":")).encode("ascii")).hexdigest()),
        catalyst=dict(rule="request X=1,Y=0,P=0,S=1 -> physical 7; otherwise clean",
                      changed_rows=len(changed_rows), changed_requests=[9],
                      changed_14bit_positions=changed_positions,
                      reversal_rows=len(reversal_rows), true_crossing=true_crossing),
        new_reader=dict(questions=len(record["trace"]),
                        presses=sum(mask.bit_count() for _, mask, _ in record["trace"]),
                        actions=actions, missing_spare=spare not in actions,
                        support=len(support), complete=complete,
                        reversal=record["reversal"], crossing=record["crossing"],
                        identical_clean_trace=record["trace"] == clean["trace"],
                        identical_clean_tree=record["tree"] == clean["tree"],
                        statuses=dict(sorted(statuses.items())), errors=errors),
        old_reader=dict(questions=len(old["trace"]), actions=old["actions"],
                        frontier_equal=old["frontier"] == old_clean["frontier"],
                        trace_equal=old["trace"] == old_clean["trace"]),
        pair_audit=audit,
    )
    return result


if __name__ == "__main__":
    write = mode()
    result = run()
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    save("review247.json", encoded(result), write)

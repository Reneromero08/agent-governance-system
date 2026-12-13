"""Use a failed branch to propose observations and synthesize an acquisition policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from itertools import combinations

from inquiry_base import check, digest, ident, KIND, wrap
from inquiry_core import WORDS, encode, priority, recall, reopen, unpack, write_policy
from panels_inquiry import cases
from plan_inquiry import Planner, allowed, menu, shape


def unresolved(node):
    if node[0] == "unresolved":
        return node[1]
    if node[0] == "query":
        for _, branch in node[2]:
            found = unresolved(branch)
            if found:
                return found
    return []


def probe(device, condition, patterns):
    # Test products only against states still confused in the failed leaf.
    # The integer XOR builds an odd-parity set from the raw single taps.
    asked = 0
    for left, right in combinations(condition, 2):
        g, y = device.roles[left]
        h, z = device.roles[right]
        if g != h or y == z:
            continue
        known = (q for q in menu(device).questions if allowed(q[1], patterns))
        if any(q[3][left] != q[3][right] for q in known):
            continue
        taps = [sum(1 << i for i in range(256) if i >> j & 1) for j in range(8)]
        for width in range(1, 9):
            for indices in combinations(range(8), width):
                mask = sum(1 << j for j in indices)
                if allowed(mask, patterns):
                    continue
                odd = 0
                for j in indices:
                    odd ^= taps[j]
                for k, deck in enumerate(device.decks):
                    asked += 1
                    val = [128-2*(deck[i] & odd).bit_count() for i in (left, right)]
                    if val[0] != val[1]:
                        return dict(asked=asked, wires=list(indices), orbit=list(shape(mask)),
                                    address=k, pair=[left, right], readings=val)
    return dict(asked=asked)


def batch(planners, weights, patterns):
    logs = [p.build(weights, patterns) for p in planners]
    first = next((i for i, r in enumerate(logs) if not r["success"]), None)
    info = dict(solved=sum(r["success"] for r in logs), plans=len(logs),
                evaluated=sum(r["work"][0] for r in logs), trace=ident(logs))
    return info, first, (None if first is None else logs[first])


def learn(training, validation, code, neural):
    weights, patterns = unpack(code)
    planners = [Planner(menu(q)) for q in training]
    initial, at, log = batch(planners, weights, patterns)
    info = dict(exploration=initial, diagnosis=None, candidates=[], selected=False)
    if at is None:
        return code, info
    states = unresolved(log["tree"])
    check(states, "No failed branch")
    device = training[at]
    info["diagnosis"] = dict(task=at, failed=log, family=states,
                             installation=ident(vars(device)))
    change = probe(device, states, patterns)
    info["intervention"] = change
    if "orbit" in change:
        patterns = patterns+(tuple(change["orbit"]),)
    def order(i):
        size = sum(abs(u-v) for u, v in zip(WORDS[i], weights, strict=True))
        return size, -neural[i], i
    best, progress = weights, -1
    info["ranking"] = ident([float(v).hex() for v in neural])
    for k in sorted(range(len(WORDS)), key=order):
        candidate = WORDS[k]
        grade = batch(planners, candidate, patterns)[0]
        info["candidates"].append(dict(grade, instruction=list(candidate)))
        if grade["solved"] > progress:
            best, progress = candidate, grade["solved"]
        if progress == len(training):
            break
    # This prediction and the candidate are fixed before scoring validation.
    info["prediction"] = dict(rule=list(best), orbits=list(map(list, patterns)),
                            test="More complete trees at the same price ceiling than the prior rule",
                            attempted_repair=planners[at].build(best, patterns))
    fresh = [Planner(menu(q)) for q in validation]
    before = batch(fresh, weights, patterns)[0]
    after = batch(fresh, best, patterns)[0]
    info["validation"] = dict(before=before, after=after)
    if after["solved"] > before["solved"]:
        info["selected"] = True
        return encode(best, patterns), info
    return code, info


def update(rd, raw, pin):
    obj, codes = reopen(raw, pin)
    check(rd == len(codes), "Skipped update")
    before = obj["weights"]
    proposed, data = learn(cases(rd, 0, 24), cases(rd, 10000, 32), codes[-1], priority(before))
    record = dict(rd=rd, parent=pin, before=ident(before), data=data, kept=False,
                  emission=ident(codes[-1]))
    weights = before
    if proposed != codes[-1]:
        source = obj["source"].encode()
        altered, info = write_policy(source, before, obj["events"], proposed)
        record["training"] = info
        test = dict(record, kept=True, emission=ident(proposed))
        try:
            restored = recall(source, altered, obj["events"]+[test])
            check(restored == codes+[proposed], "Inexact transfer")
        except ValueError as err:
            record["veto"] = str(err)
        else:
            record, weights = test, altered
    record["weights"] = ident(weights)
    out = wrap(KIND, dict(obj, events=obj["events"]+[record], weights=weights))
    reopen(out, digest(out))
    return out

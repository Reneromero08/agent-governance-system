"""Price early departures against completing the current transition, with explicit loops.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter
from math import fsum

from possibilities import (ALL, CHOICES, FAMILY, FACES, FEE, HAS, HOME, KEYS, MASS, NO, PINS,
                           PLAIN, POPULATIONS, STOP, UNIT, YES, check, digest, encode, families,
                           ready, seal, set_bits, source_hashes, verify)

METHODS = ("adaptive", "resolve", "finish", "protected")
# Only the latter seven-command control forbids short probes.
LONG_ONLY = [tuple((a, edges) for a, edges in choices if a % 2) for choices in CHOICES]
LEN = len(KEYS)
DEPLOY = range(LEN-1, -1, -1)
EDGES = [dict(choices) for choices in CHOICES]
MASKS = dict(zip(FACES, FAMILY))
ACTIVE = [tuple((x, p) for x, p in enumerate(m) if p) for m in MASS]


def exact_status(r):
    # The next family after seeing a full x is r & HAS[x]. If all
    # possible x imply the same family (or answer) we can leave.
    transitions = [r & h for h in HAS]
    by_face = {}
    for f, mask in MASKS.items():
        k = {transitions[x] for x in set_bits(f) if transitions[x]}
        s = r & mask
        by_face[f] = (s, len(k) <= 1 or not (s & YES and s & NO),
                      sum(bool(transitions[x]) for x in set_bits(f)) <= 1)
    return [by_face[f] for f in FACES]


def totals(values):
    # Sums over the populations containing each possible next profile.
    sums = [0.0]*8
    for i, value in values.items():
        for x in POPULATIONS[i]:
            sums[x] += value
    return sums


def design(r, state, arm, fee, future=None, again=None):
    # Values are unnormalized. Scale the children's values by the
    # likelihood of a previous scout when its status is overwritten.
    weights = [(r & h).bit_count() for h in HAS]
    costs = [0.0]*LEN
    policy = bytearray([STOP])*LEN
    choices = LONG_ONLY if arm == "protected" else CHOICES
    for i in DEPLOY:
        s, exact, whole = state[i]
        if not s:
            continue
        done = whole if arm == "finish" else exact
        best = float("inf")
        if future is None:
            if done:
                continue
        elif i:
            if not (s & YES and s & NO):
                continue
            next_cost = again if s == r else future[s]
            best = sum(next_cost[x]*v for x, v in ACTIVE[i])
            if done:
                costs[i] = best
                continue
        weight = sum(weights[x]*v for x, v in ACTIVE[i])
        for ask, edges in choices[i]:
            total = weight*(7+fee if ask % 2 else 1)
            for j, scale in edges:
                total += scale*costs[j]
            if total < best-1e-7:
                best = total
                policy[i] = ask
        check(best < float("inf"), "No query available")
        costs[i] = best
    check(policy[0] != STOP, "Free reset")
    return bytes(policy)


def leaves(policy, fee):
    # Walk each route separately, even when two routes end with
    # the same local status. They may have different prices.
    live = [(0, 1, 0)]
    while live:
        i, scale, price = live.pop()
        a = policy[i]
        if a == STOP:
            yield i, scale, price
            continue
        cost = price+(7+fee if a % 2 else 1)
        for j, q in EDGES[i][a]:
            live.append((j, scale*q, cost))


def value(r, state, policy, fee, past):
    # Evaluate under a FIXED population. Divide out the probability
    # of returning to this family. Demand progress under ordinary
    # realizations too, so a missing exceptional event cannot stall us.
    rows = list(set_bits(r))
    later = dict.fromkeys(rows, 0.0)
    spent = [0]*8
    stay = [0]*8
    plain = [0]*8
    for i, q, price in leaves(policy, fee):
        s = state[i][0]
        if not s:
            continue
        for x, v in ACTIVE[i]:
            spent[x] += q*v*price
            if s == r:
                stay[x] += q*v
                plain[x] += q*PLAIN[i][x]
        if s == r or not (s & YES and s & NO):
            continue
        costs = past[s]
        law = MASS[i]
        for j in set_bits(s):
            a, b, c, d = POPULATIONS[j]
            later[j] += q*(law[a]+law[b]+law[c]+law[d])*costs[j]
    result = {}
    for j in rows:
        a, b, c, d = POPULATIONS[j]
        progress = 4*UNIT-(stay[a]+stay[b]+stay[c]+stay[d])
        if progress <= 0 or plain[a]+plain[b]+plain[c]+plain[d] >= 4*UNIT:
            return None
        result[j] = (spent[a]+spent[b]+spent[c]+spent[d]+later[j])/progress
    return result


def reachable(table):
    pool = {ALL}
    todo = [ALL]
    while todo:
        r = todo.pop()
        for i, _, _ in leaves(table[r], 0):
            s = r & FAMILY[i]
            if s & YES and s & NO and s not in pool:
                pool.add(s)
                todo.append(s)
    return pool


def compile_policy(arm, fee=FEE):
    check(arm in METHODS and fee >= 0, "Wrong design")
    options = arm in ("adaptive", "protected")
    past, aggregates, table = {}, {}, {}
    audit = Counter()
    for r in families():
        if not options:
            # Only intersections of exact profile observations occur.
            closed = ALL
            for h in HAS:
                if r & h == r:
                    closed &= h
            if closed != r:
                continue
        state = exact_status(r)
        seed = design(r, state, arm, fee)
        base = value(r, state, seed, fee, past)
        check(base, "Reference cannot progress")
        rule, values = seed, base
        if options:
            candidate = design(r, state, arm, fee, aggregates, totals(base))
            if candidate != seed:
                actual = value(r, state, candidate, fee, past)
                if actual is None:
                    audit["stalled"] += 1
                elif fsum(actual.values()) < fsum(base.values())-1e-7:
                    rule, values = candidate, actual
                    audit["accepted"] += 1
                else:
                    audit["no_gain"] += 1
        past[r] = values
        aggregates[r] = totals(values)
        table[r] = rule
    used = reachable(table)
    output = {str(r): table[r].hex() for r in sorted(used)}
    return dict(selected=output, synthesized=len(table), reachable=len(used), changes=audit,
                costs=[round(past[ALL][i], 10) for i in range(70)],
                mean=round(fsum(past[ALL].values())/70, 10))


def compile_all(write=False):
    verify()
    ready()
    result = {}
    for arm in METHODS:
        p = compile_policy(arm)
        print(arm, p["synthesized"], p["reachable"], p["mean"], p["changes"], flush=True)
        result[arm] = p
    names = [*PINS, "possibilities.py", "synthesis.py"]
    record = dict(hashes=source_hashes(HOME, names), fee=FEE, keys=KEYS, tables=result)
    seal("policies.json", encode(record), write)
    print("Policy digest", digest("policies.json"), flush=True)

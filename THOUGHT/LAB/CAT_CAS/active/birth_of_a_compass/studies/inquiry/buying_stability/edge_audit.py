"""Verify the stopping experiment with literal edge sets and forward path counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter
from hashlib import sha256
import numpy as np

from edges import EDGES, HOME, POPS, check, encode, seal, source_hashes, states
from one_purchase import HORIZON, exact
from possibilities import digest, read

PIN = "a345c8d5a36fe062c2d34dddd935e5a52f8e9a694026dee81233660b004b5cdf"


def audit_world(w, rules, index, results):
    # Use bit sets of the edges seen in the actual record. The scheduler
    # can consult only the family inferred from those edges and the
    # current edge, never the hidden endpoint or true population.
    vertices = sorted(w)
    events = [(e, [k for k, x in enumerate(vertices) if x in ends])
              for e, ends in enumerate(EDGES) if w.intersection(ends)]
    n = 1 << len(events)
    ids = np.arange(n)
    masks = [sum(1 << j for j, pop in enumerate(POPS) if pop.intersection(EDGES[e])) for e, _ in events]
    all_worlds = (1 << len(POPS))-1
    votes = sum(1 << j for j, pop in enumerate(POPS) if {1, 2, 4} <= pop)
    possible = [all_worlds]
    for m in masks:
        possible += [u & m for u in possible]
    names = np.asarray([index[u] for u in possible])
    fixed = [sum(1 << j for j, pop in enumerate(POPS) if x in pop) for x in vertices]
    cert = np.array([[int((r & m & votes) == 0 or (r & m & votes) == (r & m))
                      for r in possible] for m in fixed], dtype=object)
    # Propagate the selective and immediate histories from the empty set.
    # Slot four denotes an unused full measurement.
    histories = np.zeros((2, 5, n), dtype=object)
    histories[:, 4, 0] = 1
    # Independently compute the informed upper bound with local endpoints
    # grouped BEFORE maximizing and the full set of edges as memory.
    already = cert
    optimum = np.zeros(n, dtype=object)
    lower = []
    for h in range(1, HORIZON+1):
        next_h = np.zeros_like(histories)
        fixed_value = np.zeros_like(already)
        best = np.zeros_like(optimum)
        for bit, (e, slots) in enumerate(events):
            toggle = 1 << bit
            zeros = ids[(ids & toggle) == 0]
            ones = zeros+toggle
            count = len(slots)
            before = histories[:, :, zeros]+histories[:, :, ones]
            next_h[:, :4, ones] += before[:, :4]*count
            choose = rules[HORIZON-h, names[ones], e]
            unspent = before[0, 4]
            for slot in slots:
                next_h[0, slot, ones] += unspent*choose
                next_h[1, slot, ones] += before[1, 4]
            next_h[0, 4, ones] += unspent*(~choose)*count
            after = ids | toggle
            take = already[slots[0], after].copy()
            if count == 2:
                take += already[slots[1], after]
            best += np.maximum(take, optimum[after]*count)
            fixed_value += already[:, after]*count
        histories, already, optimum = next_h, fixed_value, best
        check(all(total == 12**h for total in histories.sum(axis=(1, 2))), "Lost paths")
        lower.append(optimum[0])
    check(not histories[:, 4].any(), "Unused reading")
    totals = (histories[:, :4]*cert).sum(axis=(1, 2)).tolist()
    check(totals == [results["selective"], results["first"]] and lower[-1] == results["oracle"],
          "Edge-set audit failed")
    return n


def report(write=False):
    check(digest("one_purchase.json") == PIN, "Different experiment")
    data = read("one_purchase.json")
    _, rules, receipt = exact()
    check(sha256(rules.tobytes()).hexdigest() == data["policy"] and receipt == data["tape_receipt"],
          "Different policy")
    index = {r: i for i, r in enumerate(states())}
    values = data["counts"][str(HORIZON)]["by_world"]
    sizes = Counter()
    for j, w in enumerate(POPS):
        sizes[audit_world(w, rules, index, {k: v[j] for k, v in values.items()})] += 1
    wins = sum(a > b for a, b in zip(values["selective"], values["first"]))
    ties = sum(a == b for a, b in zip(values["selective"], values["first"]))
    record = dict(hashes=source_hashes(HOME, ["one_purchase.json", "edge_audit.py"]),
                  worlds=len(POPS), sets=sizes, paths=70*12**HORIZON, wins=wins, ties=ties)
    seal("edge_check.json", encode(record), write)
    print("Independent path audit", record["paths"], "wins", wins, "ties", ties, flush=True)

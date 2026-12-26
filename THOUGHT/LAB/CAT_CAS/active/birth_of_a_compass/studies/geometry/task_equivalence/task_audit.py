"""Score learned equivalence on hidden labels, exhaustive outcomes and altered tasks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

from discovery import learn
from selection import compile_plan, decoder, verify_distance
from apparatus_tasks import require, Task


def truth_blocks(bench, geometry):
    groups = []
    for i in range(-15, 0):
        groups.append(tuple(bench.worlds.index((d, a)) for d in (i, i+16) for a in (0, 32)))
    learned = {frozenset(b.tokens) for b in geometry.blocks if len(b.tokens) == 4}
    require(learned == set(map(frozenset, groups)), "Wrong quartet partition")
    for p, t in enumerate(bench.columns):
        require({bench.worlds[x] for x in geometry.pairs[p]} == {(t, 0), (t, 32)}, "Wrong pivot")
    for x, row in enumerate(geometry.symbols):
        for p, z in enumerate(row):
            require(bench.reference(x, p, 1 << z), "Wrong local alphabet")
    return groups


def prices(groups, menus):
    # Hidden quartet order is used for scoring only.
    return tuple(not any(menus[x] & menus[y] for x, y in combinations(group, 2))
                 for group in groups)


def score(bench, plan, truth, table):
    cases, valid, switched = 0, 0, 0
    for x in range(62):
        original = sum(bench.reference(x, p, mask) << i
                       for i, (p, _, mask) in enumerate(plan.probes))
        require(original == plan.words[x], "Oracle readout mismatch")
        # Negative control. Rotate the hidden command wiring by one after training.
        for error in [0]+[1 << j for j in range(len(plan.probes))]:
            chosen = table[original ^ error]
            cases += 1
            valid += (truth[x] >> chosen) & 1
            switched += 1-((truth[x] >> ((chosen+1) % 64)) & 1)
    require(cases == valid == 62*(len(plan.probes)+1), "Unsafe answer")
    return Counter(cases=cases, correct=valid, shifted_wrong=switched)


def run_task(bench, geometry, groups, size, index, replay):
    task = Task(bench, size, index)
    yes, record, initial, log = learn(geometry, 64, task.act)
    require(task.pulses == size*len(log), "Uncharged reward")
    # The policy consumed during compilation must be recoverable on the tape.
    archive, = bench.store((bytes(v for row in log for v in row),))
    history = iter(zip(*[iter(archive)]*3, strict=True))

    def feedback(x, action):
        prev, a, ok = next(history)
        require(prev == x and a == action, "Training replay mismatch")
        return ok

    learned, replayed, _, _ = learn(geometry, 64, feedback)
    require(yes == learned and record == replayed and next(history, None) is None,
            "History drift")
    plan = compile_plan(geometry, learned)
    lookup = decoder(plan)
    physical = bench.replay(plan, index) if replay else None
    # Only now open the complete reward table.
    truth = task.oracle()
    require(all((truth[x] >> a) & 1 == ok for x, a, ok in log), "Reward mismatch")
    verify_distance(plan, truth, 1)
    bill = prices(groups, truth)
    extra = sum(bill)
    selected = {bench.columns[p] % 16 for p in plan.additions}
    require(selected == {bench.worlds[g[0]][0] % 16 for g, need in zip(groups, bill) if need}
            and len(selected) == extra == record["final"] == len(plan.additions) == len(plan.probes)-93,
            "Wrong number or location of purchases")
    minimum, conservative = (sum(prices(groups, seq)) for seq in reversed(initial))
    require((minimum, conservative) == record["before"] and minimum <= extra <= conservative,
            "Incorrect initial bounds")
    require(all(yes[x] & yes[y] for x, y in plan.shared) and len(plan.shared) == 15-extra,
            "Unwitnessed merge")
    unequal = sum(truth[x] != truth[y] for x, y in plan.shared)
    equal_only = sum(len({truth[x] for x in g}) == 4 for g in groups)
    stats = score(bench, plan, truth, lookup)
    stats.update(tasks=1, full_sweep=62*64, full_address=15, added=extra,
                 equal_only=equal_only, conservative=conservative, lower=minimum,
                 first=record["first"], paid=record["paid"], training_pulses=task.pulses,
                 merges=len(plan.shared), unequal=unequal, improved=int(extra < conservative))
    example = None
    if replay:
        example = dict(physical=physical, record=record, probes=plan.probes,
                       merges=plan.shared, answers=plan.answers, groups=groups)
    fingerprint = sha256(archive+json.dumps(plan).encode("ascii")).hexdigest()
    return stats, example, fingerprint


def graphs(geometry):
    """Every simple graph on four vertices is realizable by action sets."""
    edges = tuple(combinations(range(4), 2))
    checked = Counter()
    for graph in range(64):
        menus = [1]*62
        for block in geometry.blocks:
            if len(block.tokens) == 4:
                for j, x in enumerate(block.tokens):
                    menus[x] = (1 << j) | sum(1 << (4+k) for k, edge in enumerate(edges)
                                                if graph >> k & 1 and j in edge)
        yes, record, _, _ = learn(geometry, 64, lambda x, a: (menus[x] >> a) & 1)
        need = 15 if graph == 0 else 0
        require(record["final"] == need, "Incorrect graph price")
        for f in (0, 1, 2, 3):
            plan = compile_plan(geometry, yes, f)
            verify_distance(plan, menus, f)
            require(len(plan.probes) == (2*f+1)*31+need, "Graph inventory mismatch")
            checked["plans"] += 1
        if graph == 3:
            # Edges 01 and 02 exist. Their endpoints 1 and 2 have no common action.
            x, y, z, _ = next(b.tokens for b in geometry.blocks if len(b.tokens) == 4)
            require(menus[x] & menus[y] and menus[x] & menus[z] and not menus[y] & menus[z],
                    "Transitivity control")
            checked["nontransitive_control"] += 1
        checked["graphs"] += 1
    return checked

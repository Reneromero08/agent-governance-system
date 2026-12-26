"""Verify the adaptive full-address tree on the minimum installed bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: full recovery in a finite calibration study
"""
from collections import Counter
from hashlib import sha256
import json
from random import Random

from address import build, read
from address_proof import certify
from inspection import SETTINGS, answer, require
from predicate import report
from purchases import HERE, bench, peers
from resolution import extend


def inspect(tree, members):
    copies = [(t, j) for t, block in members.items() for j in range(len(block))]
    require(len(copies) == 108, "Installation mismatch")
    tests, depths, clean = Counter(), Counter(), Counter()
    scenarios = []
    visited = set()
    for d, a in SETTINGS:
        for bad in (None, *copies):
            log = []

            def send(p, j, code):
                bit = answer(p, code, d+a) ^ int((p, j) == bad)
                log.append((p, j, code, bit))
                return bit

            decision = read(tree, send)
            require(decision == (d, a), "Wrong address")
            used = {entry[:2] for entry in log}
            require(len(used) == len(log) and used.issubset(copies), "Illegal assignment")
            depths[len(log)] += 1
            tests.update(cases=1, correct=1, impacted=int(bad in used))
            if bad is None:
                clean[len(log)] += 1
            if bad is None or bad in used:
                path = tuple(row[-1] for row in log)
                require(path not in visited, "Path collision")
                visited.add(path)
                scenarios.append((d, a, bad, log))

    def all_leaves(node, trail):
        if isinstance(node, int):
            require(trail in visited, "Unreachable leaf")
            return 1
        return sum(all_leaves(child, trail+(b,)) for b, child in enumerate(node[2:]))

    leaves = all_leaves(tree, ())
    require(leaves == len(scenarios) == 62+tests["impacted"] and max(depths) == 10
            and tests["cases"] == 62*109, "Coverage gap")
    return scenarios, dict(tests=tests, depths=depths, clean=clean, leaves=leaves)


def replay(tree, scenarios, rows, members, digest):
    inputs, wiring = Random(2581000), Random(2581001)
    totals, clean, depths, shifts = Counter(), Counter(), Counter(), Counter()
    for d, a, bad, expected in scenarios:
        trace, touched = [], set()

        def contact(t, copy, code):
            idx, sign = members[t][copy]
            require(idx not in touched, "Repeated peer")
            touched.add(idx)
            pair = tuple(inputs.randrange(64) for _ in range(2))
            law = tuple(wiring.sample(range(64), 64))
            offset = d+a
            if bad == (t, copy):
                delta = next(k for k in range(1, 64)
                             if answer(t, code, offset+k) != answer(t, code, offset))
                offset += delta
                shifts[delta] += 1
            bit, cost, _ = peers.operate(rows[idx], law, pair, offset,
                                         lambda ask: report(code, sign, ask), digest)
            totals.update(cost)
            if bad is None:
                clean.update(cost)
            trace.append((t, copy, code, bit))
            return bit

        require(read(tree, contact) == (d, a) and trace == expected, "Pulse replay divergence")
        depths[len(trace)] += 1
        totals.update(trials=1, replies=len(trace), exact=1)
        if bad is None:
            clean.update(trials=1, replies=len(trace))
    require(sum(shifts.values()) == clean["replies"] == len(scenarios)-62, "Missed error")
    return dict(results=totals, clean=clean, depths=depths, shifts=shifts)


def evaluate():
    files = ("adaptive.py", "address.py", "address_proof.py", "Address.lean", "resolution.json")
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in files}
    prior = json.loads((HERE/"resolution.json").read_bytes())
    tree, counts = build()
    digest = sha256()
    rows, members, setup = extend(digest)
    require(json.loads(json.dumps(setup)) == prior["bank"], "Changed bank")
    scenarios, check = inspect(tree, members)
    actual = replay(tree, scenarios, rows, members, digest)
    print(check, actual["results"], flush=True)
    cert = certify(tree)
    return dict(primary=True, search=counts, policy=tree, replies=10, inventory=108,
                check=check, physical=actual, lean=cert, tape=setup["tape"],
                pulse_sha256=digest.hexdigest(), sources=sources)


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"adaptive.json"), opts.write)
    print(result["lean"]["status"], result["physical"]["clean"])

"""Transfer a bit when one calibrated link is unreliable.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B outliers.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter
from hashlib import sha256
import json
from random import Random

import numpy as np

import drift
from drift import lab, pop, require, bench, peers, messages
import resilient

PIVOTS = range(-15, 16)


def prepare(digest):
    tape = pop.tape_state()
    source = json.loads((lab.HERE.parent/"selective_resolution"/"faults.json").read_bytes())
    rows = [tuple(row) for case in source["primes"]["twins"] for row in case["rows"]]
    members = {t: [] for t in PIVOTS}
    unused = []
    costs = [Counter() for _ in range(4)]
    rng = np.random.default_rng(2281000)

    def install(row, index, stage, pivots):
        law = tuple(Random(2281000+index).sample(range(64), 64))
        for t in pivots:
            flag, cost, _ = peers.operate(row, law, (-t, -t), 0, resilient.identify, digest)
            costs[stage].update(cost)
            if flag == "dark":
                return False
            if flag is not None:
                packet, = pop.transport((bytes([t+15, flag]),), rng, tape)
                key, sign = packet[0]-15, packet[1]
                require((row[1]-key*row[0]) % 64 == 32*sign, "False registration")
                if len(members[key]) >= 3:
                    return False
                members[key].append((index, sign))
                return True
        return False

    for index, row in enumerate(rows):
        if not install(row, index, 0, PIVOTS):
            unused.append(index)
    archived = [t for t in PIVOTS if members[t]]
    started = sum(map(len, members.values()))
    used = set(rows)
    new = []
    for copies in (1, 2, 3):
        added = 0
        for t in PIVOTS:
            if len(members[t]) >= copies:
                continue
            b = next(j for j in range(t % 64 or 64, 100000, 64)
                     if (1, j, j+1) not in used and drift.smooth(j) and drift.smooth(j+1))
            row = (1, b, b+1)
            require(install(row, len(rows), copies, (t,)), "Bad manufactured channel")
            rows.append(row)
            used.add(row)
            added += 1
        new.append(added)
    require(len(used) == len(rows) and all(len(block) == 3 for block in members.values()),
            "Invalid copies")
    evidence = dict(archived_origins=archived, archived_units=started, unused=unused,
                    additions=new, members=members, setup=costs, additions_rows=rows[24:],
                    tape=pop.receipt(tape))
    return rows, members, evidence


def reference(q, residue):
    # Model the emitted bit using the externally known residue, without words.
    gap = (residue-q.pivot) % 64
    if gap in (0, 32):
        return int(gap == 0)
    return 1-q.inherited if gap % (2 << q.level) == 0 else q.inherited


def exhaustive():
    stats = Counter()
    depths = Counter()
    for t in PIVOTS:
        for a in (0, 32):
            for flip in [None]+[(u, j) for u in PIVOTS for j in range(3)]:
                asked = set()

                def contact(q, k):
                    key = q.pivot, k
                    require(key not in asked, "Duplicate")
                    asked.add(key)
                    return reference(q, t+a) ^ int(key == flip)

                verdict = resilient.correct(contact)
                stats.update(cases=1, correct=int(verdict == (a == 0)), affected=int(flip in asked))
                depths[len(asked)] += 1
    return dict(results=stats, depths=depths)


def physical(rows, members, digest):
    inputs, shuffle = Random(2282000), Random(2282001)
    costs, depths, clean = Counter(), Counter(), Counter()
    for d in PIVOTS:
        for a in (0, 32):
            path = []

            def record(q):
                path.append(q)
                return reference(q, a+d)

            require(messages.decide(15, record) == (a == 0), "Bad ideal path")
            for changed in [None]+[(q.pivot, k) for q in path for k in range(2)]:
                states, log = {}, []

                def fire(q, k):
                    key = q.pivot, k
                    require(key not in states, "Duplicate physical peer")
                    idx, sign = members[q.pivot][k]
                    law = tuple(shuffle.sample(range(64), 64))
                    x = tuple(inputs.randrange(64) for _ in range(2))
                    offset = a+d+32*(key == changed)
                    out, cost, _ = peers.operate(rows[idx], law, x, offset,
                                                 lambda ask: resilient.reply(q, sign, ask), digest)
                    require(out == reference(q, offset), "Wrong local bit")
                    states[key] = out
                    log.append((q, k, out))
                    costs.update(cost)
                    if changed is None:
                        clean.update(cost)
                    return out

                answer = resilient.correct(fire)
                history = iter(log)

                def replay(q, k):
                    u, other, out = next(history)
                    require((q, k) == (u, other), "Divergence")
                    return out

                require(resilient.correct(replay) == answer and next(history, None) is None,
                        "Invalid corrected replay")
                require(changed is None or changed in states, "Missed target")
                plain = messages.decide(15, lambda q: reference(q, a+d) ^ int((q.pivot, 0) == changed))
                depths[len(states)] += 1
                costs.update(cases=1, correct=int(answer == (a == 0)), bits=len(states),
                             plain_wrong=int(plain != (a == 0)))
    return dict(results=costs, depths=depths, clean_cost=clean)


def collisions(rows, members, digest):
    rng = Random(2282010)
    costs = Counter()
    examples = []
    for copies in (1, 2):
        for d in PIVOTS:
            bad = [[], []]
            for t in PIVOTS:
                for k in range(copies):
                    idx, sign = members[t][k]
                    row = rows[idx]
                    z = (-row[1]*pow(row[0], -1, 64)) % 64
                    c, other = d, d+32
                    if t == d:
                        if copies == 1:
                            c += 1
                            other += 1
                        elif k == 0:
                            c += 32
                        else:
                            other += 32
                    if c != d:
                        bad[0].append((t, k))
                    if other != d+32:
                        bad[1].append((t, k))
                    u = next(a for a in range(1, 64, 2) if (a*(z+c)-z-other) % 64 == 0)
                    law = tuple(rng.sample(range(64), 64))
                    new = tuple(u*v % 64 for v in law)
                    pair = tuple(rng.randrange(64) for _ in range(2))
                    alt = tuple((z+u*(v-z)) % 64 for v in pair)
                    require(len(set(new)) == 64 and all(
                        (y-z-u*(x-z)) % 64 == 0 for x, y in zip((*pair, sum(pair)+c),
                                                               (*alt, sum(alt)+other), strict=True)),
                            "Bad twin")
                    # The affine equality plus label scaling handles all words.
                    # Verify every relevant actual message mode as well.
                    for level in range(5):
                        for incoming in (0, 1):
                            q = messages.Query(t, level, incoming)

                            def policy(ask):
                                return resilient.reply(q, sign, ask)

                            first = peers.operate(row, law, pair, c, policy, digest)
                            second = peers.operate(row, new, alt, other, policy, digest)
                            require(first == second, "Rival transcript leak")
                            costs.update(first[1])
                            costs.update(second[1])
                            costs["matches"] += 1
            require(list(map(len, bad)) == [1, 1], "Fault budget")
            examples.append(dict(copies=copies, discrepancy=d, bad=bad))
    return dict(pairs=examples, costs=costs)


def evaluate():
    digest = sha256()
    rows, members, setup = prepare(digest)
    oracle = exhaustive()
    trials = physical(rows, members, digest)
    paired = collisions(rows, members, digest)
    tested, actual = oracle["results"], trials["results"]
    primary = (len(setup["archived_origins"]) == 14 and setup["additions"][0] == 17 and
               tested["correct"] == tested["cases"] == 62*94 and
               actual["correct"] == actual["cases"] == 62*11 and
               max(oracle["depths"]) == max(trials["depths"]) == 11 and
               len(paired["pairs"]) == 62 and paired["costs"]["matches"] == 31*31*3*10)
    files = ("OUTLIERS.md", "resilient.py", "outliers.py", "verification.json")
    return dict(primary=primary, inventory=setup, flips=oracle, physical=trials,
                twins=paired, tape=setup["tape"], evidence_sha256=digest.hexdigest(),
                sources=lab.sources(files))


if __name__ == "__main__":
    args = bench.options()
    result = evaluate()
    lab.save(result, "outliers.json", args.write)
    print(result["primary"], result["inventory"]["archived_units"], result["inventory"]["additions"])
    print(result["flips"], result["physical"], result["twins"]["costs"])

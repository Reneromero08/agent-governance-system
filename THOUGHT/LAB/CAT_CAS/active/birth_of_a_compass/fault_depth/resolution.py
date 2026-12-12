"""Measure how many installations full recovery needs under arbitrary binary errors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: full recovery in a finite calibration study
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from random import Random

import numpy as np

from inspection import PIVOTS, SETTINGS, answer, require
from predicate import report
from purchases import HERE, bank, bench, outliers, peers, pop, resilient
from install_proof import certify
from quartet import adversary, assignments


def requests(f):
    extra = [(t, code) for code in (63, 32) for t in PIVOTS]
    return f*extra + [(t, 48) for t in PIVOTS] + [(t, 96) for t in range(-15, 0)]


def signatures(f):
    asks = requests(f)
    words = {sum(answer(t, code, d+a) << j for j, (t, code) in enumerate(asks)): (d, a)
             for d, a in SETTINGS}
    require(len(words) == 62 and len(asks) == 46+62*f, "Repeated signature or wrong price")
    distances = Counter((x ^ y).bit_count() for x, y in combinations(words, 2))
    require(min(distances) == 2*f+1, "Code distance")
    return words, dict(f=f, price=len(asks), distances=distances)


def extend(digest):
    rows, members, original = bank(digest)
    tape, price, new = pop.tape_state(), Counter(), []
    rng = np.random.default_rng(2481010)
    for t in range(-15, 0):
        b = next(j for j in range(t % 64, 100000, 64)
                 if (1, j, j+1) not in rows and
                 outliers.drift.smooth(j) and outliers.drift.smooth(j+1))
        row = (1, b, b+1)
        idx = len(rows)
        law = tuple(Random(2481011+idx).sample(range(64), 64))
        flag, cost, _ = peers.operate(row, law, (-t, -t), 0, resilient.identify, digest)
        price.update(cost)
        require(flag in (0, 1), "Calibration failed")
        packet, = pop.transport((bytes([t+15, flag]),), rng, tape)
        p, sign = packet[0]-15, packet[1]
        require(p == t and (b-p) % 64 == sign*32, "Wrong registration")
        members[p].append((idx, sign))
        rows.append(row)
        new.append(dict(t=p, index=idx, row=row, sign=sign))
    require(len({idx for block in members.values() for idx, _ in block}) == 108 and
            len(set(rows)) == len(rows), "Reused peer")
    return rows, members, dict(prior_tape=original["tape"], added=new,
                                extra_price=price, tape=pop.receipt(tape))


def decode(reading, words):
    matched, = (label for word, label in words.items() if (reading ^ word).bit_count() <= 1)
    return matched


def validate(digest, rows, members):
    inputs, shuffles = Random(2481000), Random(2481001)
    words, _ = signatures(1)
    trials, clean, faults, deltas = Counter(), Counter(), Counter(), Counter()
    all_asks = requests(1)
    for d, a in SETTINGS:
        offset = d+a
        intact, changed = 0, 0
        used = Counter()
        for j, (pivot, code) in enumerate(all_asks):
            idx, sign = members[pivot][used[pivot]]
            used[pivot] += 1
            law = tuple(shuffles.sample(range(64), 64))
            pair = tuple(inputs.randrange(64) for _ in range(2))

            def receive(shift, charges):
                value, cost, _ = peers.operate(
                    rows[idx], law, pair, offset+shift,
                    lambda ask: report(code, sign, ask), digest)
                require(value == answer(pivot, code, offset+shift), "Wrong pulse bit")
                charges.update(cost)
                charges.update(replies=1)
                return value

            honest = receive(0, clean)
            shift = next(k for k in range(1, 64) if answer(pivot, code, offset+k) != honest)
            deltas[shift] += 1
            intact |= honest << j
            changed |= receive(shift, faults) << j

        require(all(used[t] == len(members[t]) for t in PIVOTS), "Unequal bank use")
        require(intact ^ changed == (1 << 108)-1, "Missing physical error")
        require(words[intact] == (d, a), "Calibration leak")
        # Nonadaptive messages allow exact reuse of all unaffected purchases.
        for fault in [0]+[1 << j for j in range(108)]:
            received = (intact & ~fault) | (changed & fault)
            recovered = decode(received, words)
            trials.update(cases=1, exact=int(recovered == (d, a)))
    require(trials["cases"] == trials["exact"] == 62*109, "Single fault escaped")

    # Use a closest pair to force an ambiguous two-error explanation.
    x, y = next((x, y) for x, y in combinations(words, 2) if (x ^ y).bit_count() == 3)
    mask = x ^ y
    wrong = y ^ (mask & -mask)
    require((wrong ^ x).bit_count() == 2 and decode(wrong, words) == words[y],
            "Missing two-error control")
    return dict(results=trials, clean=clean, inverted=faults, deltas=deltas,
                two_errors=dict(truth=words[x], false=words[y], changed=hex(wrong ^ x)))


def evaluate():
    files = ("RESOLUTION.md", "resolution.py", "quartet.py", "Copies.lean", "install_proof.py",
             "depth.json")
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in files}
    prior = json.loads((HERE/"depth.json").read_bytes())
    witnesses = adversary(prior["policy"])
    distances = [signatures(f)[1] for f in range(6)]
    check = assignments()
    digest = sha256()
    rows, members, setup = extend(digest)
    outcome = validate(digest, rows, members)
    print("copies", len(requests(1)), outcome["results"], "extra", setup["extra_price"], flush=True)
    proof = certify()
    return dict(primary=True, neighbors=witnesses, quartet=check, distances=distances,
                bank=setup, tape=setup["tape"], physical=outcome, lean=proof,
                pulse_sha256=digest.hexdigest(), sources=sources)


if __name__ == "__main__":
    options = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"resolution.json"), options.write)
    print(result["lean"]["status"], "quartet states", result["quartet"]["subproblems"])

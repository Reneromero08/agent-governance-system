"""Exploratory full-inverse evaluation using two overlapping response channels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B walk_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

import experiment as exp
import instrument as ins
from walk import recover

HERE = Path(__file__).resolve().parent
MODES = ("identity", "target_slip", "mixed", "cycle", "shuffle", "merge", "spoof", "substitute")


@lru_cache(8192)
def simulate(p, t, row, mapping, paired):
    """Cache only entire identical simulations. Charge every presentation."""
    a, b, c = (n % p for n in row)
    paid = []
    pulses = 0

    def ask(total, m, n):
        nonlocal pulses
        if not 0 <= m < p or (n is not None and not 0 <= n < p):
            raise ValueError("Command out of range")
        k = mapping[m] if n is None else mapping[m]+mapping[n]
        pulses += 1 if n is None else 2
        hit = ((c if total else b)+k*a) % p == 0
        if paired:
            honest = (row[1+int(total)] + (m+(n or 0))*row[0]) % p == 0
            if honest != hit:
                raise ValueError("Counterfactual diverged")
        paid.append((total, m, n, hit))
        return hit

    result = recover(p, t, ask)
    if pulses > p + 2*p*(2*p-1) + 1:
        raise ValueError("Pulse budget exceeded")
    transcript = iter(paid)

    def replay(total, m, n):
        ct, cm, cn, bit = next(transcript)
        if ct != total or cm != m or cn != n:
            raise ValueError("Unpurchased bit")
        return bit

    if result != recover(p, t, replay) or next(transcript, None) is not None:
        raise ValueError("Replay failed")
    return result, pulses, len(paid)


def complete(inverse, law):
    return len(inverse) == len(law) and all(law[m] == i for i, m in enumerate(inverse))


def enumerate_maps():
    counts = {}
    for p in (2, 3, 5, 7):
        maps = permutations(range(p)) if p == 7 else product(range(p), repeat=p)
        exact = rejected = 0
        for law in maps:
            for r in range(p):
                t = (r+1) % p
                row = 1, p-r, p-r+1
                result, _, _ = simulate(p, t, row, law, False)
                if len(set(law)) == p:
                    exp.require(complete(result.inverse, law) and result.alarm, "Wrong inverse")
                    exact += 1
                else:
                    exp.require(not result.inverse and result.alarm is None, "Incomplete accepted")
                    rejected += 1
        counts[str(p)] = dict(inverses=exact, abstentions=rejected)
    return counts


def evaluate():
    tape = exp.world.tape_state()
    shuffle = Random(510071)
    counts = {s: Counter() for s in MODES}
    digest = sha256()
    n = bad_count = 0
    for x, y, bad, jobs in exp.stream(tape):
        n += 1
        bad_count += bad
        alarms = {s: [] for s in MODES}
        for p, t, refs, laws in jobs:
            identity = ins.affine(p)
            alternatives = dict(laws, merge=(0, 0, *range(2, p)),
                                shuffle=tuple(shuffle.sample(range(p), p)))
            for s in MODES:
                plant = ins.setup(s, p, refs, x, y, alternatives[s])
                result, pulses, bits = simulate(p, t, plant.row, plant.observed,
                                               plant.counterfactual is not None)
                inverse, alarm = result
                row = counts[s]
                row["pulses"] += pulses
                row["max_pulses"] = max(row["max_pulses"], pulses)
                row["bits"] += bits
                row["no_command"] += not inverse
                row["exact_table"] += complete(inverse, plant.physical)
                row["delivered"] += bool(inverse) and plant.physical[inverse[t]] == t
                row["false_trust"] += inverse == identity and plant.physical != identity
                row["false_distrust"] += inverse != identity and plant.physical == identity
                alarms[s].append(alarm)
                digest.update(bytes((p, t, 2 if alarm is None else alarm, len(inverse), *inverse)))
        for s in MODES:
            counts[s][("bad_" if bad else "clean_")+exp.classify(alarms[s])] += 1

    exp.require((n, bad_count) == (32000, 3200), "Cohort changed")
    for row in counts.values():
        row["extra_credits"] = row["pulses"]*4
        for prefix, size in (("bad_", bad_count), ("clean_", n-bad_count)):
            for key in ("flag", "accept", "abstain"):
                row.setdefault(prefix+key, 0)
            exp.require(sum(row[prefix+i] for i in ("flag", "accept", "abstain")) == size,
                        "Incomplete counts")
    sources = {f: sha256((HERE/f).read_bytes()).hexdigest()
               for f in ("WALK.md", "walk.py", "walk_test.py", "results.json")}
    exp.require(exp.pinned() == json.loads((HERE/"results.json").read_bytes())["sources"],
                "Base run sources changed")
    return dict(n=n, jobs=n*3, faults=bad_count, rows=counts, initial_credits=n, sources=sources,
                tape=exp.world.receipt(tape), decisions_sha256=digest.hexdigest(),
                enumeration=enumerate_maps())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = evaluate()
    path = HERE/"walk.json"
    raw = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode("ascii")
    if args.write:
        path.write_bytes(raw)
    exp.require(raw == path.read_bytes(), "Walk drift")
    print(data["enumeration"])
    for s, row in data["rows"].items():
        print(s, row["exact_table"], row["delivered"], row["bad_flag"], row["clean_flag"],
              row["no_command"], row["pulses"])

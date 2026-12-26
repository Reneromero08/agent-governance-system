"""Private choices in calibrated arithmetic worlds, with matched doubles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import prod
from pathlib import Path
from random import Random

import bench

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"intervention_calibration"
spec = spec_from_file_location("calibration_run", PREVIOUS/"experiment.py")
base = module_from_spec(spec)
spec.loader.exec_module(base)
require = base.require

PRIMES = tuple(p for p in base.probe.PANEL if p >= 5)
PERIOD = prod(base.probe.PANEL)
ROUNDS = 8
PER_DIRECTION = 3*ROUNDS
BATCHES = ("A_binary", "A_fresh", "B_binary", "B_fresh")


def shift(row):
    a, b, c = row
    return a, b+PERIOD*a, c+PERIOD*a


def draws(p, pairs, secrets, guesses):
    return [[((0, 1) if phase == 0 else tuple(pairs.sample(range(2, p), 2)),
              secrets.getrandbits(1), guesses.getrandbits(1)) for _ in range(ROUNDS)]
            for sender in range(2) for phase in range(2)]


def maps(p, rngs):
    return tuple(tuple(rng.sample(range(p), p)) for rng in rngs)


def panel(tape):
    generators = (Random(674001), Random(674002))
    private = (Random(674003), Random(674004), Random(674005))
    for i, (x, y, injected, jobs) in enumerate(base.stream(tape)):
        if i % 100 == 0:
            laws = {p: maps(p, generators) for p in PRIMES}
        yield x, y, injected, [(p, laws[p], draws(p, *private)) for p, *_ in jobs]


class Record:
    def __init__(self):
        self.row = Counter()
        self.digest = sha256()
        self.begin()

    def begin(self):
        self.agree = True
        self.abstain = False
        self.scores = [0]*4

    def add(self, p, left, right, exchange):
        r = self.row
        r["local_pulses"] += left.pulses+right.pulses
        r["local_bits"] += left.bits+right.bits
        self.digest.update(bytes([p]))
        self.digest.update(left.paid)
        self.digest.update(right.paid)
        if exchange is None:
            r["unavailable_jobs"] += 1
            self.abstain = True
            return
        match = left.chart.root == right.chart.root
        self.agree &= match
        r["matching_roots"] += match
        scores, trace, false_readings = exchange
        self.digest.update(trace)
        r["physical_readout_differences"] += false_readings
        r["joint_bits"] += len(trace)//3
        r["joint_pulses"] += 2*len(trace)//3
        for i, count in enumerate(scores):
            self.scores[i] += count
            r[BATCHES[i]+"_bits_correct"] += count

    def end(self):
        r = self.row
        r["abstentions"] += self.abstain
        if self.abstain:
            return
        r["all_roots_agree"] += self.agree
        hits = [v == PER_DIRECTION for v in self.scores]
        for key, hit in zip(BATCHES, hits, strict=True):
            r[key+"_passes"] += hit
        r["binary_passes"] += hits[0] and hits[2]
        r["fresh_passes"] += hits[1] and hits[3]
        r["mutual_passes"] += all(hits)
        r["joint_passes"] += self.agree and all(hits)

    def report(self):
        r = dict(self.row)
        r["credits"] = 4*(r["local_pulses"]+r["joint_pulses"])
        r["paid_sha256"] = self.digest.hexdigest()
        return r


def job(records, x, y, shifted, p, laws, challenges):
    local_a = bench.train(p, x, laws[0])
    local_b = {state: bench.train(p, state, laws[1]) for state in {x, y, shifted}}
    require(local_b[shifted] == local_b[x], "Shift changed local evidence")
    prepared = {}
    measured = {}
    for mode in bench.MODES:
        state = shifted if mode == "shifted" else y if mode == "twin" else x
        right = local_b[state]
        if local_a.chart is None or right.chart is None:
            measured[mode] = None
        else:
            if right.chart not in prepared:
                prepared[right.chart] = bench.prepare((local_a.chart, right.chart), challenges)
            measured[mode] = bench.exchange(mode, p, (x, state), laws, prepared[right.chart])
        records[mode].add(p, local_a, right, measured[mode])
    # Compare commands and exact readouts. Hidden physical states are scored separately.
    for mode in bench.DOUBLES:
        require((measured[mode] is None) == (measured["shared"] is None), "Availability leak")
        if measured[mode] is not None:
            require(measured[mode][1] == measured["shared"][1], "Paid distinction")


def withheld():
    p = 59
    rngs = (Random(674006), Random(674007))
    rows = []
    for pair in base.world.TWINS:
        for row in pair["rows"]:
            x = tuple(row)
            a, b = maps(p, rngs)
            outcomes = [bench.train(p, state, law) for state, law in
                        ((x, a), (x, b), (shift(x), b))]
            rows.append(dict(roots=[r.chart.root if r.chart else None for r in outcomes],
                             pulses=sum(r.pulses for r in outcomes),
                             bits=sum(r.bits for r in outcomes)))
    a = [tuple(row["roots"]) for row in rows]
    return dict(prime=p, cases=rows, unavailable=sum(None in v for v in a),
                matched_controls=sum(x == y and x is not None for x, y, _ in a),
                shifted_separated=sum(x != z and None not in (x, z) for x, _, z in a))


def sources():
    prior = json.loads((PREVIOUS/"results.json").read_bytes())
    require(base.pinned() == prior["sources"], "Previous run drift")
    old_walk = json.loads((PREVIOUS/"walk.json").read_bytes())
    for path, expected in old_walk["sources"].items():
        require(sha256((PREVIOUS/path).read_bytes()).hexdigest() == expected, "Walk drift")
    names = ("experiment.py", "observer.py", "bench.py", "PROTOCOL.md",
             "../intervention_calibration/walk.json")
    return {f: sha256((HERE/f).read_bytes()).hexdigest() for f in names}


def evaluate():
    pinned = sources()
    tape = base.world.tape_state()
    records = {name: Record() for name in bench.MODES}
    n = different = 0
    for x, y, injected, jobs in panel(tape):
        n += 1
        different += injected
        for record in records.values():
            record.begin()
        moved = shift(x)
        for p, laws, challenges in jobs:
            job(records, x, y, moved, p, laws, challenges)
        for record in records.values():
            record.end()
    require(n == 32000 and different == 3200, "Cohort drift")
    results = {k: v.report() for k, v in records.items()}
    for mode, row in results.items():
        require(row["joint_bits"] == (3*n-row.get("unavailable_jobs", 0))*4*ROUNDS,
                "Charge mismatch")
        if mode in bench.DOUBLES:
            require(row["paid_sha256"] == results["shared"]["paid_sha256"], "Trace mismatch")
    primary = (results["shared"]["joint_passes"] == n and
               results["isolated"]["joint_passes"] == results["one_way"]["joint_passes"] == 0)
    return dict(n=n, jobs=3*n, injections=different, period=PERIOD, primary=primary,
                bits_per_direction_phase=n*PER_DIRECTION, rows=results,
                withheld=withheld(), tape=base.world.receipt(tape), sources=pinned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    raw = (json.dumps(result, indent=2, sort_keys=True)+"\n").encode("ascii")
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(raw)
    require(raw == path.read_bytes(), "Rerun drift")
    print("primary", result["primary"], "held out", result["withheld"]["shifted_separated"])
    for name, row in result["rows"].items():
        print(name, *(row[k] for k in ("all_roots_agree", "binary_passes", "fresh_passes",
                                      "joint_passes", "abstentions")))

"""Use anonymous plans on independently calibrated old Compass hardware models.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B apparatus_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import sys

import experiment as exp
import learner
import population as pop

HERE = exp.HERE
sys.path.insert(1, str(HERE.parent/"new_measurements"))
import rig
from run import P
from math import prod


def evaluate():
    tape = pop.tape_state()
    seed = pop.SEEDS[0]
    _, board, training, _ = next(pop.cases(seed, tape))
    base = json.loads((HERE/"results.json").read_bytes())
    pop.require(list(board.widths) == base["example"]["widths_after_fit"], "Wrong device")
    originals = json.loads((HERE.parent/"selective_resolution"/"faults.json").read_bytes())
    rngs = (Random(873001), Random(873002))
    rows = [row for item in originals["primes"]["twins"] if item["cap"] == 2
            for row in item["rows"]]
    pop.require(len(rows) == 12, "Unexpected population")
    charges = {name: Counter() for name in ("screen", "deployed", "audit")}
    digest = sha256()
    records = []
    for source, row in enumerate(rows):
        bank = rig.instrument_bank(97, rngs)

        def buy(stage, handle, delta):
            m = board.widths[handle]
            result = rig.purchase((m,), row, delta, bank[m])
            counts = charges[stage]
            counts["comparisons"] += 1
            counts["bits"] += result.bits
            counts["pulses"] += result.pulses
            digest.update(bytes([handle]))
            digest.update(bytes.fromhex(result.digest))
            if result.signal == "dark":
                pop.require(stage == "screen", "Controller bought an unusable width")
                return None
            return int(result.signal == "match") ^ board.flips[handle]

        usable = [j for j in range(len(board.widths)) if buy("screen", j, 0) is not None]
        filtered = tuple(bytes(line[j] for j in usable) for line in training)
        model = learner.fit(filtered)
        predict = learner.planner(model, "adaptive")
        for multiplier in (1, 59):
            shift = prod(P)*multiplier
            answer, paid = exp.run_paid(predict, lambda i: buy("deployed", usable[i], shift))
            # Predictions and paid transcript are locked before any scoring queries.
            truth = bytes(paid[j] if j in paid else buy("audit", h, shift)
                          for j, h in enumerate(usable))
            pop.require(truth == bytes(board.measure(shift)[h] for h in usable),
                        "Full apparatus differs from simulator")
            records.append(dict(source=source, multiplier=multiplier, usable=len(usable),
                                paid=len(paid), exact=truth == answer, abstain=answer is None,
                                paid_widths_after_scoring=[board.widths[usable[j]] for j in paid]))
    names = ("apparatus_test.py", "results.json", "../new_measurements/rig.py",
             "../new_measurements/invent.py", "../shared_world/observer.py",
             "../intervention_calibration/walk.py", "../selective_resolution/faults.json")
    return dict(charges=charges, training_bits=len(training)*len(board.widths), rows=records,
                exact=sum(r["exact"] for r in records), paid_sha256=digest.hexdigest(),
                tape=pop.receipt(tape),
                sources={f: sha256((HERE/f).read_bytes()).hexdigest() for f in names})


if __name__ == "__main__":
    args = exp.options()
    data = evaluate()
    exp.save(data, HERE/"apparatus.json", args.write)
    print(data["exact"], data["charges"])

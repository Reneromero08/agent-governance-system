"""Exercise anonymous pulse words on reset copies of the twelve sums.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pulse_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import gcd, prod
from random import Random
import sys

import numpy as np

import active
import audit
import experiment as exp
import learner
import population as pop
import pulse
from run import P

sys.path.insert(1, str(exp.HERE.parent/"new_measurements"))
from invent import passes


def hit(row, shift, law, word):
    """Each word starts on a new copy. Accumulate the full second term."""
    a, b, _ = row
    value = b + shift*a
    for label in word:
        if not 0 <= label < len(law):
            raise ValueError("Illegal command")
        value += law[label]*a
    return passes((len(law),), value)


def search(count, ask, control):
    saved = []

    def record(word):
        answer = ask(word)
        saved.append((word, answer))
        return answer

    result = pulse.discover(count, record, control)
    history = iter(saved)

    def replay(word):
        query, answer = next(history)
        pop.require(query == word, "Different pulse word")
        return answer

    pop.require(pulse.discover(count, replay, control) == result and next(history, None) is None,
                "Discovery drift")
    return result


def run_source(row, seed, control, tape, digest):
    rng = np.random.default_rng(seed)
    board = pop.device(pop.MAIN, Random(seed))
    mixer = Random(seed+1)
    laws = [mixer.sample(range(m), m) for m in board.widths]
    stats = Counter(sources=1)
    stages = ("discovery", "calibration", "deployment", "audit")

    def buy(stage, j, word, shift=0):
        outcome = hit(row, shift, laws[j], word)
        stats[stage+"_reads"] += 1
        stats[stage+"_pulses"] += len(word)
        digest.update(bytes([stages.index(stage), j, outcome]))
        digest.update(len(word).to_bytes(2, "big")+bytes(word))
        return outcome

    local = {}
    for j, law in enumerate(laws):
        unit = search(len(law), lambda word: buy("discovery", j, word), control)
        pop.require((unit is None) == (gcd(row[0], len(law)) != 1), "Wrong dark classification")
        if unit is None:
            stats["dark"] += 1
            continue
        if unit.step is None:
            stats["failed_trays"] += 1
            continue
        local[j] = unit
    if stats["failed_trays"] or not local:
        stats["aborted"] += 1
        return dict(seed=seed, scores=stats)

    # The learner receives only the returned row. It has no access to the
    # number, identities, effects or costs of commands at any local site.
    live = pop.Device(tuple(board.widths[j] for j in local), bytes(board.flips[j] for j in local))
    transcript = []

    def read():
        length = len(transcript)
        bits = bytes(buy("calibration", j, pulse.comparison(unit, length)) ^ board.flips[j]
                     for j, unit in local.items())
        answer = pop.transport((bits,), rng, tape)[0]
        transcript.append(answer)
        return answer

    training = active.collect(read, 256)
    replay = iter(transcript)
    pop.require(active.collect(replay.__next__, 256) == training and next(replay, None) is None,
                "Collection drift")
    records = list(training or ())
    Random(seed+2).shuffle(records)
    plan = learner.fit(records) if records else None
    predict = learner.planner(plan, "adaptive")
    deployments = []
    usable = list(local)
    for multiplier in (1, 59):
        shift = prod(P)*multiplier

        def query(i, stage):
            j = usable[i]
            return buy(stage, j, (local[j].anchor,), shift) ^ board.flips[j]

        answer, paid = exp.run_paid(predict, lambda i: query(i, "deployment"))
        digest.update(bytes(paid))
        digest.update(answer or b"abstain")
        truth = bytes(paid[i] if i in paid else query(i, "audit") for i in range(len(usable)))
        pop.require(truth == live.measure(shift), "Wrong deployment response")
        stats["exact"] += answer == truth
        stats["wrong"] += answer is not None and answer != truth
        stats["withheld"] += answer is None
        stats["available"] += len(usable)
        deployments.append(dict(multiplier=multiplier, paid=len(paid), exact=answer == truth))

    found = exp.structure(plan, live)
    checks, witness = audit.check_model(plan, live)
    stats["exact_set"] = int(found["exact_set"])
    stats["exact_graph"] = int(found["exact_graph"])
    stats["valid_adaptive"] = checks.get("valid_adaptive", 0)
    stats["bad_steps"] = sum(gcd(laws[j][unit.step], len(laws[j])) != 1 for j, unit in local.items())
    stats["mismatched_rows"] = sum(bits != live.measure(t) for t, bits in enumerate(transcript))
    stats["pass"] = int(stats["exact_set"] and stats["exact_graph"] and stats["valid_adaptive"]
                        and stats["exact"] == 2 and stats["deployment_reads"] < stats["available"]
                        and not stats["bad_steps"] and not stats["mismatched_rows"])
    return dict(seed=seed, live=len(usable), steps=len(transcript)-1, checks=checks, witness=witness,
                deployments=deployments, scores=stats)


def evaluate():
    table = "../selective_resolution/faults.json"
    source = json.loads((exp.HERE/table).read_bytes())
    rows = [row for pair in source["primes"]["twins"] if pair["cap"] == 2 for row in pair["rows"]]
    pop.require(len(rows) == 12 and all(a+b == c and gcd(a, b) == 1 for a, b, c in rows), "Bad source")
    digest = sha256()
    tape = pop.tape_state()
    totals = defaultdict(Counter)
    devices = defaultdict(list)
    for i, row in enumerate(rows):
        for method in ("discovered", "first"):
            entry = run_source(row, 982000+100*i, method == "first", tape, digest)
            totals[method].update(entry["scores"])
            devices[method].append(entry)
    bad = (0, 2, 4, 6)*2
    broken = search(len(bad), lambda word: hit((1, 2, 3), 0, bad, word), False)
    rejected = broken is not None and broken.step is None
    paths = ("PULSES.md", "pulse.py", "pulse_test.py", "sweep.json", "apparatus.json", table)
    return dict(primary=bool(rejected and totals["discovered"]["pass"] == 12),
                rejected_broken=rejected, scores=totals, devices=devices, tape=pop.receipt(tape),
                trace_sha256=digest.hexdigest(), sources={s: sha256((exp.HERE/s).read_bytes()).hexdigest()
                                                         for s in paths})


if __name__ == "__main__":
    args = exp.options()
    data = evaluate()
    exp.save(data, exp.HERE/"pulses.json", args.write)
    for name, stats in data["scores"].items():
        print(name, dict(stats))
    print("Rejected broken tray", data["rejected_broken"])

"""Compare two reuse methods against a fresh pulse sweep on the same apparatus.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reuse.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter
from hashlib import sha256
import json
from math import prod
from random import Random

import numpy as np

import active
import audit
import experiment as exp
import learner
import population as pop
import pulse
import pulse_test as rig
from run import P


def cycle(local, saved):
    """Extract the final purchased cycle from a local observer's transcript."""
    answers = []
    while (word := pulse.comparison(local, len(answers))) in saved:
        answers.append(saved[word])
        if len(answers) > 1 and answers[-1]:
            if not answers[0]:
                break
            return tuple(answers[:-1])
    raise ValueError("Incomplete purchased cycle")


def discover(row, laws, totals):
    local, saved, cycles = {}, {}, {}
    for j, law in enumerate(laws):
        saved[j] = {}

        def buy(word):
            totals["discovery"] += len(word)
            if len(word) == 1:
                totals["anchors"] += 1
            answer = rig.hit(row, 0, law, word)
            saved[j][word] = answer
            return answer

        unit = rig.search(len(law), buy, False)
        if unit is not None:
            pop.require(unit.step is not None, "No generator")
            local[j] = unit
            cycles[j] = cycle(unit, saved[j])
            pop.require(len(cycles[j]) == len(law), "Short cycle")
    return local, saved, cycles


def fit(method, row, board, laws, local, saved, cycles, seed, tape, costs, digest):
    rng = np.random.default_rng(seed)
    history = []

    def read(j):
        t = len(history)
        if method == "periodic":
            return cycles[j][t % len(cycles[j])]
        word = pulse.comparison(local[j], t)
        if method == "identical" and word in saved[j]:
            return saved[j][word]
        costs[method] += len(word)
        return rig.hit(row, 0, laws[j], word)

    def advance():
        bits = bytes(read(j) ^ board.flips[j] for j in local)
        bits = pop.transport((bits,), rng, tape)[0]
        history.append(bits)
        digest.update(bits)
        return bits

    data = active.collect(advance, 256)
    transcript = list(data)
    Random(seed+2).shuffle(transcript)
    return data, learner.fit(transcript)


def changed_tray(row, shift, local, laws, live, predict, paid, answer):
    """Construct a fault after seeing the plan. This is an existence test."""
    buttons = list(local)
    hidden = next(i for i in range(len(buttons)) if i not in paid)
    j = buttons[hidden]
    anchor = local[j].anchor
    before = laws[j]
    swap = next(k for k in range(len(before)) if
                rig.hit(row, shift, before, (k,)) != rig.hit(row, shift, before, (anchor,)))
    after = before.copy()
    after[anchor], after[swap] = before[swap], before[anchor]

    def drift(i):
        h = buttons[i]
        law = after if h == j else laws[h]
        return rig.hit(row, shift, law, (local[h].anchor,)) ^ live.flips[i]

    retry, bought = exp.run_paid(predict, drift)
    pop.require(list(bought.items()) == list(paid.items()) and retry == answer and
                drift(hidden) != retry[hidden], "Fault did not preserve paid evidence")
    return dict(handle=hidden, swapped=[anchor, swap], width=len(before))


def evaluate():
    base = json.loads((exp.HERE/"pulses.json").read_bytes())
    table = json.loads((exp.HERE.parent/"selective_resolution"/"faults.json").read_bytes())
    rows = [r for pair in table["primes"]["twins"] if pair["cap"] == 2 for r in pair["rows"]]
    methods = ("fresh", "identical", "periodic")
    totals, tape, digest = Counter(), pop.tape_state(), sha256()
    records = []
    for row, ref in zip(rows, base["devices"]["discovered"], strict=True):
        seed = ref["seed"]
        board = pop.device(pop.MAIN, Random(seed))
        mixer = Random(seed+1)
        laws = [mixer.sample(range(m), m) for m in board.widths]
        costs = Counter(fresh=0, identical=0, periodic=0)
        local, saved, cycles = discover(row, laws, costs)
        live = pop.Device(tuple(board.widths[j] for j in local), bytes(board.flips[j] for j in local))
        plans = [fit(name, row, board, laws, local, saved, cycles, seed, tape, costs, digest)
                 for name in methods]
        pop.require(plans[0] == plans[1] == plans[2], "Different tables or plans")
        data, plan = plans[0]
        pop.require(len(data) == ref["steps"]+1 and
                    costs["fresh"] == ref["scores"]["calibration_pulses"] and
                    costs["discovery"] == ref["scores"]["discovery_pulses"], "Original costs drift")
        checks, witness = audit.check_model(plan, live)
        pop.require(witness is None and checks["valid_adaptive"], "Invalid rule")
        predictors = [learner.planner(model, "adaptive") for _, model in plans]
        faults = []
        for deployment in ref["deployments"]:
            shift = prod(P)*deployment["multiplier"]

            def ask(i):
                j = list(local)[i]
                return rig.hit(row, shift, laws[j], (local[j].anchor,)) ^ live.flips[i]

            answers = [exp.run_paid(fn, ask) for fn in predictors]
            answer, paid = answers[0]
            truth = bytes(ask(i) for i in range(len(local)))
            for prediction, bought in answers:
                pop.require(prediction == answer == truth and list(paid.items()) == list(bought.items()),
                            "Unequal deployments")
            pop.require(len(paid) == deployment["paid"], "Original deployment drift")
            costs["deployment"] += len(paid)
            costs["full"] += len(truth)
            costs["audit"] += len(truth)-len(paid)
            costs["exact"] += 1
            digest.update(bytes(paid)+truth)
            faults.append(changed_tray(row, shift, local, laws, live, predictors[-1], paid, answer))
        totals.update(costs)
        records.append(dict(seed=seed, costs=costs, invisible_faults=faults))
    pop.require(totals["anchors"] == base["scores"]["first"]["discovery_pulses"], "Anchor cost")
    savings = totals["full"]-totals["deployment"]
    report = {}
    for name in methods:
        setup = totals["discovery"]+totals[name]
        extra = setup-totals["anchors"]
        report[name] = dict(setup=setup, above_anchor_search=extra,
                            first_strict_saving_batch=extra//savings+1)
    paths = ("REUSE.md", "reuse.py", "pulses.json", "pulse_verification.json")
    return dict(scores=totals, methods=report, devices=records, tape=pop.receipt(tape),
                transcript_sha256=digest.hexdigest(), sources={s: sha256((exp.HERE/s).read_bytes()).hexdigest()
                                                              for s in paths})


if __name__ == "__main__":
    args = exp.options()
    data = evaluate()
    exp.save(data, exp.HERE/"reuse.json", args.write)
    print(data["scores"], data["methods"])

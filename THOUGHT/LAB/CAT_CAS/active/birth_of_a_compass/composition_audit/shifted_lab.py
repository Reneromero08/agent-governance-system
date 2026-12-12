"""Sealed inputs, purchase counts and replay for shifted addition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import identities
import boundary
import lab
from lab import require, rig, pop, bench
import swaps

HERE = Path(__file__).resolve().parent


def sources(names):
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def save(report, name, write):
    bench.write_or_check(report, str(HERE/name), write)


class Instrument(lab.Session):
    def __init__(self, device, shifts, laws, offset):
        super().__init__(device, *shifts, laws, sha256())
        self.inputs = (*shifts, sum(shifts)+offset)

    def hit(self, i, side, word):
        require(0 <= i < len(self.laws) and 0 <= side <= 2 and word, "Invalid experiment")
        arm = "operation" if side == identities.COMPOSED else "ordinary"
        self.cost[arm+"_pulses"] += len(word)
        self.cost[arm+"_words"] += 1
        return int(rig.hit(self.device.row, self.inputs[side], self.laws[i], word))


def train(index, seed, tape, digest):
    device = lab.setup(index, seed, tape)
    table, old, extra = swaps.training(device, digest)
    plan = swaps.plan_for(device, table, old, True)
    compiled = boundary.services(old, table, plan)
    return device, plan, compiled, Counter(discovery=device.costs["discovery"], archive=extra["pulses"])


def purchase(trial, plan, compiled):
    messages = []

    def ask(i, group):
        service = compiled[i, group]
        triples = trial.run(i, lambda send: identities.local(service, send))
        messages.append((i, group, triples))
        return triples

    def answer(read):
        return identities.collect(trial.device.model, trial.device.zero, plan, read)

    family = answer(ask)
    history = iter(messages)

    def replay(i, group):
        saved, axis, triples = next(history)
        require(i == saved and group == axis, "New central purchase")
        return triples

    require(answer(replay) == family and next(history, None) is None, "Incomplete replay")
    return family

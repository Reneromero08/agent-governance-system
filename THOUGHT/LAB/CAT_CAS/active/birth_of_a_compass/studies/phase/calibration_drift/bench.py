"""Rebuild paid calibrations and expose only reset and task pulses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

import guard

HERE = Path(__file__).resolve().parent
BLIND = HERE.parent/"blind_refinement"
sys.path.insert(0, str(BLIND))
import audit
import population as pop
from population import require
import pulse_test as rig
import reuse


@dataclass
class Device:
    seed: int
    row: tuple
    live: pop.Device
    laws: tuple
    anchors: tuple
    model: object
    costs: Counter


def setup(index, seed, tape):
    source = json.loads((BLIND.parent/"selective_resolution"/"faults.json").read_bytes())
    rows = [tuple(r) for pair in source["primes"]["twins"] if pair["cap"] == 2 for r in pair["rows"]]
    require(len(rows) == 12, "Unexpected source count")
    row = rows[index]
    board = pop.device(pop.MAIN, Random(seed))
    mixer = Random(seed+1)
    laws = [mixer.sample(range(m), m) for m in board.widths]
    costs = Counter()
    local, saved, cycles = reuse.discover(row, laws, costs)
    live = pop.Device(tuple(board.widths[j] for j in local), bytes(board.flips[j] for j in local))
    _, model = reuse.fit("periodic", row, board, laws, local, saved, cycles, seed, tape, costs, sha256())
    checks, witness = audit.check_model(model, live)
    require(witness is None and checks["valid_adaptive"], "Unsound initial plan")
    return Device(seed, row, live, tuple(tuple(laws[j]) for j in local),
                  tuple(site.anchor for site in local.values()), model, costs)


def changed(device, i, other):
    law = list(device.laws[i])
    anchor = device.anchors[i]
    require(anchor != other, "Trivial change")
    law[anchor], law[other] = law[other], law[anchor]
    return tuple(law)


def reverse_task(device, i, shift):
    law = device.laws[i]
    anchor = device.anchors[i]
    before = rig.hit(device.row, shift, law, (anchor,))
    return next(j for j in range(len(law)) if rig.hit(device.row, shift, law, (j,)) != before)


def random_swap(device, i, rng):
    label = rng.randrange(len(device.laws[i])-1)
    return label + (label >= device.anchors[i])


class Market:
    """One transaction. A repeated choice is charged unless the buyer cached it."""

    def __init__(self, device, shift, faults, anchors=None):
        self.device = device
        self.shift = shift
        self.laws = dict(faults)
        self.anchors = list(device.anchors if anchors is None else anchors)
        self.trace = bytearray()
        self.costs = Counter()
        self.failed = set()

    def fire(self, i, command, kind):
        require(0 <= i < len(self.anchors), "Invalid handle")
        shift = self.shift if kind == guard.TASK else 0
        response = rig.hit(self.device.row, shift, self.laws.get(i, self.device.laws[i]), (command,))
        self.trace.extend((kind, i, command, response))
        self.costs[("reference", "task", "search")[kind]] += 1
        self.costs["pulses"] += 1
        return response

    def ask(self, kind, i):
        anchor = self.anchors[i]
        if kind == guard.TASK:
            return int(self.fire(i, anchor, kind)) ^ self.device.live.flips[i]
        if kind == guard.REFERENCE:
            ok = self.fire(i, anchor, kind)
            if not ok:
                self.failed.add(i)
            return ok
        require(kind == guard.REPAIR and i in self.failed, "Search without a failed reference")
        for candidate in range(len(self.device.laws[i])):
            if candidate != anchor and self.fire(i, candidate, kind):
                self.anchors[i] = candidate
                self.failed.remove(i)
                return True
        return False


def execute(market, policy, digest):
    """Replay from replies only. Include every local search pulse in the digest."""
    tape = []

    def record(kind, i):
        answer = market.ask(kind, i)
        tape.append((kind, i, answer))
        return answer

    result = policy(record)
    history = iter(tape)

    def replay(kind, i):
        old, j, bit = next(history)
        require((old, j) == (kind, i), "Divergent query")
        return bit

    require(policy(replay) == result and next(history, None) is None, "Paid replay failed")
    require(not market.failed, "Unresolved failed reference")
    digest.update(len(market.trace).to_bytes(4, "big"))
    digest.update(market.trace)
    digest.update(result.prediction or b"withhold")
    return result, tape


def sources(names):
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def write_or_check(data, file, write):
    encoded = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode("ascii")
    target = HERE/file
    if write:
        target.write_bytes(encoded)
    require(target.read_bytes() == encoded, "Evidence drift for "+file)


def options():
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    return parser.parse_args()

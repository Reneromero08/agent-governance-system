"""Fit the message using only the small rings and freeze it before transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from learner import calibrate, outcome, program, teach
from ring import Ring, rank, require


HERE = Path(__file__).resolve().parent
LESSON = HERE / "lesson.json"


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    names = ("PROTOCOL.md", "train.py", "learner.py", "ring.py", "../blind_geometry/world.py")
    return {name: digest(HERE / name) for name in names}


class Session:
    """The learner only gets these observations and its local list of buttons."""
    def __init__(self, device):
        self.device = device
        self.before = device.old(device.bank, "basis")
        self.roles = calibrate(device.buttons, lambda b: device.probe((b,)))
        self.replies = {}

    def query(self, mask):
        if mask not in self.replies:
            word = program(self.device.p, self.roles, mask)
            self.replies[mask] = outcome(self.before, self.device.probe(word))
        return self.replies[mask]

    def check(self, mask):
        return self.device.validate(program(self.device.p, self.roles, mask))


def cost(p, masks):
    return dict(masks=masks, sensor=10+10*p*(3+masks),
                presses=2*10*p*(3+2*p*masks))


def training_set():
    fs = list(range(1, 255))
    Random(62008).shuffle(fs)
    representatives = {}
    for f in fs:
        representatives.setdefault(rank(f, 8), f)
    require(set(representatives) == set(range(2, 9)), "Missing training rank")
    return list(representatives.values())


def train(write=False):
    initial = sources()
    tables, records = [], []
    for i, f in enumerate(training_set()):
        dev = Ring(8, f, 62080+i)
        dev.check_buttons(False)
        view = Session(dev)
        table = {m: view.query(m) for m in range(1, 256) if m.bit_count() % 2 == 0}
        tables.append(table)
        records.append(dict(seed=dev.seed, f=f, rank=rank(f, 8), counts=dict(Counter(table.values())),
                            audit=dev.audit()))
    code, scores = teach(8, tables)
    require(initial == sources(), "Training files changed")
    data = dict(sources=initial, message=code, seven_bits=f"{code:07b}",
                scores=scores, observations_sha256=sha256(encode(tables)).hexdigest(),
                records=records, per_device=cost(8, 127))
    raw = encode(data)
    if write:
        LESSON.write_bytes(raw)
    require(LESSON.read_bytes() == raw, "Frozen lesson differs")
    print("Training only", data["seven_bits"], "score", scores[code], "of 7",
          "maximizers", [i for i, n in scores.items() if n == scores[code]],
          "lesson", digest(LESSON), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Freeze the training artifact")
    train(parser.parse_args().write)

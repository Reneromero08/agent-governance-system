"""Run independent readers on stripped observations and commit all pre-purchase forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blind.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from hashlib import sha256
import json

from slot import HERE, MODEL, METHODS, digest, encode, frozen_policy, journal, player, seal

PAID = HERE / "observations.jsonl"
ACTIONS, COMMIT = HERE / "actions.jsonl", HERE / "blind.json"


def trajectories(raw, table):
    rows = iter(map(json.loads, raw.splitlines()))
    for _ in range(64):
        people = [player(table) for _ in range(4)]
        for observer in people:
            next(observer)
        for _ in range(16):
            public, j, bits = next(rows)
            for observer, bit in zip(people, bits, strict=True):
                observer.send((public, j, bit))
        for _ in range(80):
            public, j, bits = next(rows)
            yield [observer.send(public) for observer in people]
            for observer, bit in zip(people, bits, strict=True):
                observer.send((j, bit))
    if next(rows, None) is not None:
        raise ValueError("Unexpected observations")


def predict(write=False):
    raw = PAID.read_bytes()
    key = sha256()
    issued, actions = [], []
    for batch in trajectories(raw, frozen_policy()):
        if batch[0] != batch[3]:
            raise ValueError("Return and alias observers separated")
        for choice in batch:
            key.update(journal([choice.forecast(k) for k in METHODS]))
        actions.append([choice.log() for choice in batch])
        issued.append(batch)
    seal(ACTIONS, journal(actions), write)
    result = dict(input=sha256(raw).hexdigest(), policy=digest(MODEL), actions=digest(ACTIONS),
                  learner=digest(HERE / "slot.py"), driver=digest(HERE / "blind.py"),
                  commitment=key.hexdigest(), panels=len(issued), methods=METHODS)
    seal(COMMIT, encode(result), write)
    print("Blind forecast commitment", result["commitment"], flush=True)
    return issued


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    predict(parser.parse_args().write)

"""Replay every decision from stripped observations before opening the hidden faces.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B public_run.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from hashlib import sha256
import json

from retention import Bank, HERE, METHODS, digest, encode, histories, journal, seal, sources

TEST = HERE / "test_paid.jsonl"
MODEL = HERE / "policy.json"
LOG = HERE / "actions.jsonl"
RECEIPT = HERE / "public.json"
PIN = "6535e5daedee9b6ec0fcb32a924d67ac4d29beb973e23f8cbe1ff548d4ffe067"


def blind(raw, table):
    for i, col, face, answer in histories(raw, 5):
        if i == col == 0:
            banks = [Bank(table) for _ in range(5)]
        bank = banks[col]
        weights = bank.issue()
        evidence = face.evidence(*answer)
        retention = bank.observe(evidence)
        yield face, weights, evidence, retention


def predict(write=False):
    policy = json.loads(MODEL.read_bytes())
    if digest(MODEL) != PIN or any(policy[k] != v for k, v in sources().items()):
        raise ValueError("Policy or training implementation changed")
    data = TEST.read_bytes()
    forecasts = list(blind(data, tuple(policy["table"])))
    if len(forecasts) != 12800:
        raise ValueError("Missing test decisions")
    # Store each row in fixed history order. Commit all forecasts, including
    # the common map, so the independent replay can reconstruct every site.
    key = sha256()
    rows = []
    for face, weights, evidence, retention in forecasts:
        key.update(journal([[face.anchor, face.mean, face.delta, weights]]))
        rows.append([*weights[:19], retention, evidence[-1], evidence[3], face.variance])
    seal(LOG, journal(rows[i:i+5] for i in range(0, len(rows), 5)), write)
    summary = dict(faces=len(forecasts), methods=METHODS, commitment=key.hexdigest(),
                   actions=digest(LOG), input=sha256(data).hexdigest(), model=PIN,
                   driver=digest(HERE / "public_run.py"))
    seal(RECEIPT, encode(summary), write)
    print("Public forecasts", summary["faces"], summary["commitment"], flush=True)
    return forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    predict(parser.parse_args().write)

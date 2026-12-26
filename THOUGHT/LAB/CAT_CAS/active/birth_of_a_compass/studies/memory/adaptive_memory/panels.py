"""Create fresh paired worlds, then expose only public readings and one paid answer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B panels.py train
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "online_map"))
from paired_views import (ARCHIVE, ORIGINAL_LOG, Source, alternatives, digest, experiment, plan,
                          require, seal, sources as parent_sources, view)
sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_beliefs import vote
from CAT_CAS._lib.compass_replay import buyer, encode, journal, ordered_rows

PIN = "021f18f36f607cef0b7edffac5a0f09242334729c784e710b6fa80e2d8efa9a6"
ARCHIVED = "7ef0016b3a015feac45399631b15286e3a6f331c478477f076f5aa64f4afcbb6"
IDS = dict(train=range(1000, 1032), test=range(1100, 1132))
ARMS = ("forward", "reverse", "rule", "shuffle", "coin")
POLICY = HERE / "policy.json"


def paths(split):
    return tuple(HERE / (split+"_"+n) for n in ("raw.jsonl", "paid.jsonl", "tape.json"))


def inputs(split):
    hashes = {str((HERE.parent / "online_map" / name).resolve().relative_to(HERE.parent)): v
              for name, v in parent_sources().items()}
    require(digest(HERE / "PROTOCOL.md") == PIN and
            digest(HERE.parent / "online_map/records.jsonl") == ARCHIVED, "Changed protocol or parent")
    frozen = dict(protocol=PIN, previous=ARCHIVED, parent=hashes, engine=digest(HERE / "panels.py"),
                  io=digest(HERE.parents[2] / "_lib/compass_replay.py"),
                  decoder=digest(HERE.parents[2] / "_lib/compass_beliefs.py"))
    if split == "test":
        fit = json.loads(POLICY.read_bytes())
        require(fit["paid"] == digest(paths("train")[1]), "Different training input")
        frozen["policy"] = digest(POLICY)
    return frozen


def schedule(s):
    rng = np.random.default_rng(2700000000+s)
    if s in IDS["train"]:
        lengths = [int(rng.integers(20, 29)) for _ in range(2)]
    else:
        lengths = [int(rng.choice([*range(14, 20), *range(29, 37)])),
                   int(rng.choice([*range(8, 20), 29, 30]))]
    return (16+lengths[0], 16+sum(lengths)), rng.integers(2, size=80).tolist()


def worlds(split, index, spec):
    (first, second), flags = spec
    if index < 16:
        return [True]
    mid = first <= index < second
    return [not mid, mid, True, False] + ([bool(flags[index-16])] if split == "test" else [])


def observations(rows, split):
    for row in rows:
        s, i = row["s"], row["i"]
        answers = []
        for coherent in worlds(split, i, schedule(s)):
            j = row["q"] if coherent else row["mapped"]
            number = buyer(row["zero"], row["truth"][int(not coherent)])(j)
            y = vote(number)
            require(y is not None, "Ambiguous vote")
            answers.append((j, y))
        require(len({y for j, y in answers}) == 1, "Unpaired signs")
        yield [view(row), answers]


def generate(split, write=False):
    raw, paid, tape = paths(split)
    frozen = inputs(split)
    templates = list(zip(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()),
                         map(json.loads, ARCHIVE.read_bytes().splitlines()), strict=True))
    require(len(templates) == 96, "Missing setup")
    seed = 2500000000 if split == "train" else 2600000000
    ordered = {s: [] for s in IDS[split]}
    plans = {s: plan(s) for s in ordered}
    keys, logs, totals = set(), [], Counter()
    for i, previous in enumerate(templates):
        src = Source(*previous)
        src.seed = src.lab.seed = seed+10000*i
        src.lab.tape.w = replace(src.lab.tape.w, seed=src.seed)
        src.lab.packet_loan = np.random.default_rng(src.seed+61)
        for offset, s in enumerate(ordered):
            x, library, _, _, _ = experiment(s, i)
            faces, j, k = alternatives(s, i, library, plans[s])
            zero, one = src.sample(offset)
            require(all(a+b == 256 for a, b in zip(zero, one, strict=True)), "Coupling")
            totals["ambiguous"] += sum(vote(a) is None for a in zero)
            totals["incorrect"] += sum(vote(a) == 1 for a in zero)
            ordered[s].append(dict(s=s, i=i, public=x, zero=zero, truth=faces, q=j, mapped=k))
        receipt = src.receipt()
        require(receipt["before"] == receipt["after"] and receipt["pre"] == receipt["post"]
                and receipt["phase"]["pre"] == receipt["phase"]["post"], "Loan restoration")
        batch = {src.seed+k for k in receipt["streams"]}
        require(keys.isdisjoint(batch) and min(batch) >= seed and max(batch) < seed+100000000,
                "Overlapping randomness")
        keys.update(batch)
        logs.append(receipt)
        totals["rows"] += receipt["phase"]["phase_rows"]
        for k in ("reads", "packet_bytes", "toggles"):
            totals[k] += receipt[k]
    require(totals["ambiguous"] == totals["incorrect"] == 0, "Failed vote")
    rows = [row for block in ordered.values() for row in block]
    require(frozen == inputs(split), "Changed inputs")
    seal(raw, journal(rows), write)
    seal(paid, journal(observations(rows, split)), write)
    data = dict(sources=frozen, raw=digest(raw), paid=digest(paid), totals=dict(**totals, keys=len(keys)),
                receipts=sha256(encode(logs)).hexdigest())
    seal(tape, encode(data), write)
    print(split, data["raw"], data["totals"], flush=True)
    return data


def load(split):
    raw, paid, tape = paths(split)
    meta = json.loads(tape.read_bytes())
    require(inputs(split) == meta["sources"] and digest(raw) == meta["raw"]
            and digest(paid) == meta["paid"], "Changed tape")
    rows = list(ordered_rows(raw.read_bytes(), ((s, i) for s in IDS[split] for i in range(96))))
    require(journal(observations(rows, split)) == paid.read_bytes(), "Different observations")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=IDS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    generate(args.split, args.write)

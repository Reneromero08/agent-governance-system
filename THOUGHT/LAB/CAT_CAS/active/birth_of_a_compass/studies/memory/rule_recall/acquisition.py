"""Generate fresh histories and release one paid answer per observer after each public view.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B acquisition.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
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
PARENT = HERE.parent / "adaptive_memory"
sys.path.insert(0, str(PARENT))
from panels import (ARCHIVE, ORIGINAL_LOG, POLICY, Source, alternatives, buyer, digest, encode,
                    experiment, inputs, journal, ordered_rows, plan, require, seal, view, vote)

PIN = "49d9261193872c4d591e1ab35c4bbef566caf3643e27d8bc34ec6cc94df11b79"
PREVIOUS = "2364c89177bbaa5184062ed471a6f542a878fb34ee6059b1bc264a593b4690fd"
FIT = "6535e5daedee9b6ec0fcb32a924d67ac4d29beb973e23f8cbe1ff548d4ffe067"
RAW, PAID, TAPE = [HERE / f for f in ("records.jsonl", "observations.jsonl", "tape.json")]
IDS = range(1300, 1364)
ARMS = ("return", "novel", "shuffle", "alias")


def sources():
    require(digest(HERE / "PROTOCOL.md") == PIN and digest(POLICY) == FIT
            and digest(PARENT / "test_raw.jsonl") == PREVIOUS, "Registration or parent drift")
    return dict(registered=PIN, previous=PREVIOUS, engine=digest(HERE / "acquisition.py"),
                parent=inputs("test"))


def schedule(s):
    spec = plan(s)
    x, y = np.random.default_rng(2900000000+s).integers(22, 29, size=2).tolist()
    return dict(a=spec["a"], b=spec["b"], gap=16+x, fork=16+x+y)


def targets(row, spec, library):
    i = row["i"]
    b, shuffled = row["truth"]
    if i < spec["fork"]:
        return [b if i < spec["gap"] else shuffled]*4
    # The alias is a counterexample conditioned on the probe. The other
    # worlds are independent of the site selected for purchase.
    rng = np.random.default_rng(3000000000+1000*row["s"]+i)
    alias = b
    for sign in (0, 1):
        sites = [j for j in range(16) if j != row["q"] and b >> j & 1 == sign]
        for j in rng.choice(sites, size=4, replace=False).tolist():
            alias ^= 1 << j
    require((alias ^ b).bit_count() == 8 and alias.bit_count() == 8
            and (alias ^ b) >> row["q"] & 1 == 0, "Invalid alias")
    return [b, library[spec["b"] ^ 2], shuffled, alias]


def expose(rows):
    for row in rows:
        j = row["q"]
        answers = [vote(buyer(row["zero"], y)(j)) for y in row["faces"]]
        require(None not in answers and answers[0] == answers[3], "Unpaired answer")
        yield [view(row), j, answers]


def generate(write=False):
    frozen = sources()
    templates = list(zip(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()),
                         map(json.loads, ARCHIVE.read_bytes().splitlines()), strict=True))
    require(len(templates) == 96, "Template count")
    logs, keys, costs = [], set(), Counter()
    panels = {s: [] for s in IDS}
    plans = {s: schedule(s) for s in IDS}
    for i, template in enumerate(templates):
        src = Source(*template)
        src.seed = src.lab.seed = 2800000000+10000*i
        src.lab.tape.w = replace(src.lab.tape.w, seed=src.seed)
        src.lab.packet_loan = np.random.default_rng(src.seed+61)
        for offset, s in enumerate(IDS):
            x, rules, _, _, _ = experiment(s, i)
            pair, j, mapped = alternatives(s, i, rules, plans[s])
            zero, one = src.sample(offset)
            require(all(m+n == 256 for m, n in zip(zero, one, strict=True)), "Tape coupling")
            costs["incorrect"] += sum(vote(n) == 1 for n in zero)
            costs["ambiguous"] += sum(vote(n) is None for n in zero)
            row = dict(s=s, i=i, public=x, zero=zero, truth=pair, q=j, mapped=mapped)
            row["faces"] = targets(row, plans[s], rules)
            panels[s].append(row)
        receipt = src.receipt()
        require(receipt["before"] == receipt["after"] and receipt["pre"] == receipt["post"]
                and receipt["phase"]["pre"] == receipt["phase"]["post"], "Tape restoration")
        batch = {src.seed+k for k in receipt["streams"]}
        require(keys.isdisjoint(batch) and min(batch) >= src.seed and max(batch) < src.seed+10000,
                "Randomness reuse")
        keys.update(batch)
        logs.append(receipt)
        costs["rows"] += receipt["phase"]["phase_rows"]
        for k in ("reads", "packet_bytes", "toggles"):
            costs[k] += receipt[k]
        if (i+1) % 24 == 0:
            print(i+1, "templates x", len(IDS), "streams", flush=True)
    require(costs["incorrect"] == costs["ambiguous"] == 0, "Incomplete decoding")
    rows = [row for history in panels.values() for row in history]
    require(frozen == sources(), "Source changed")
    seal(RAW, journal(rows), write)
    seal(PAID, journal(expose(rows)), write)
    data = dict(sources=frozen, records=digest(RAW), observed=digest(PAID),
                restoration=sha256(encode(logs)).hexdigest(), totals=dict(**costs, keys=len(keys)))
    seal(TAPE, encode(data), write)
    print(data["records"], data["totals"], flush=True)
    return data


def load():
    data = json.loads(TAPE.read_bytes())
    require(data["sources"] == sources() and data["records"] == digest(RAW)
            and data["observed"] == digest(PAID), "Sensor journal drift")
    rows = list(ordered_rows(RAW.read_bytes(), ((s, i) for s in IDS for i in range(96))))
    require(journal(expose(rows)) == PAID.read_bytes(), "View mismatch")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    generate(parser.parse_args().write)

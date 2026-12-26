"""Rebuild fresh paired tape measurements and four evaluator-only worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B acquire.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib.compass_generation import COMPASS, TEMPLATES, generate
from CAT_CAS._lib.compass_panels import mapped_row, plan
from CAT_CAS._lib.compass_replay import encode, journal, ordered_rows, source_hashes

sys.path.insert(0, str(HERE.parent / "rule_recall"))
from slot import apply_rule, digest, frozen_policy, seal

IDS = range(1500, 1564)
SEED = 3100000000
RAW, TAPE = HERE / "records.jsonl", HERE / "tape.json"
PINS = {
    "PROTOCOL.md": "e55af8483ba15c0942f5b33826bbc4cb588a3f21ae3eaf03cc38c5a62bcf2e0d",
    "../rule_recall/results.json": "df20e0896454e0f78ac50b987b8ca13994aab1b19de605fe804f939da6a4955e",
    "../rule_recall/records.jsonl": "1f32aae002783521b09c9ad0aacdacfd1ca648809d9cc3219264256079237fc6",
    "../rule_recall/slot.py": "4151abac3fcfd2f9eacd27001789ce8a8ec6c76856351648fffeefd8f18a7e4b",
    **{"../"+str(path.relative_to(COMPASS)): value for path, value in TEMPLATES.items()},
}


def require(test, why):
    if not test:
        raise ValueError(why)


def provenance():
    frozen_policy()
    require(source_hashes(HERE, PINS) == PINS, "Registration or parent drift")
    names = ("generation", "measurements", "panels", "replay", "beliefs")
    return dict(hashes=source_hashes(HERE, [*PINS, "acquire.py"]),
                libraries={k: digest(HERE.parents[2] / f"_lib/compass_{k}.py") for k in names})


def schedule(s):
    spec = plan(s)
    x, y = np.random.default_rng(2900000000+s).integers(22, 29, 2).tolist()
    a, b = spec["a"], spec["b"]
    return dict(a=a, b=b, third=32*(3-a//32-b//32)+b%32, gap=16+x, fork=16+x+y)


def worlds(row, spec):
    b, shuffled = row["truth"]
    i, x = row["i"], row["public"]
    if i < spec["fork"]:
        return [b if i < spec["gap"] else shuffled]*4
    return [b, apply_rule(spec["b"] ^ 2, x), apply_rule(spec["third"], x), shuffled]


def records():
    info = json.loads(TAPE.read_bytes())
    for name, value in provenance().items():
        require(info[name] == value, "Changed measurement inputs")
    raw = RAW.read_bytes()
    require(sha256(raw).hexdigest() == info["records"], "Raw tape drift")
    return ordered_rows(raw, ((s, i) for s in IDS for i in range(96)))


def acquire(write=False):
    pins = provenance()
    batch = generate(IDS, SEED, mapped_row)
    raw = journal(batch.rows())
    require(batch.totals == dict(incorrect=0, ambiguous=0, reads=201326592, packet_bytes=201326592,
                                 toggles=0, rows=24576, keys=18528), "Unexpected sensor costs")
    log = dict(**pins, first_seed=SEED, stride=10000, streams=list(IDS),
               totals=batch.totals, receipts=batch.digest, records=sha256(raw).hexdigest(),
               restarts_per_trajectory=96*49*256, registration="f3b21ac9")
    seal(RAW, raw, write)
    seal(TAPE, encode(log), write)
    print("Restored", len(batch.blocks), "histories", batch.totals, log["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    acquire(parser.parse_args().write)

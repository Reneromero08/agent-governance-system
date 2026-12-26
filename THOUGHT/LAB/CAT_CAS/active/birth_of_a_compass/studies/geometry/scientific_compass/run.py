"""Rebuild the Scientific Compass evidence. Only --write updates the report.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from hashlib import sha256
import json
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from worlds import Bench, HERE, require
from controls import controls
from evaluate import evaluate
from observers import fit

RESULT = HERE / "results.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    names = ("PROTOCOL.md", "worlds.py", "votes.py", "observers.py", "evaluate.py",
             "controls.py", "run.py", "../discovery_law/predict.py", "../discovery_law/panels.py",
             "../discovery_law/independent.py", "../discovery_law/observer.py",
             "../../birth_of_a_distinction/world.py", "../../../../_lib/formula.py")
    return {name: digest(HERE / name) for name in names}


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def replay(write=False):
    hashes = sources()
    checks = controls()
    print("Direct pilot and small partition controls passed.", flush=True)
    bench = Bench()
    tables = fit(bench)
    training = [t.export() for t in tables]
    print("Training frozen", [len(rows) for rows in training], flush=True)
    data = dict(sha256=hashes, controls=checks, training=training)
    for kind, n, seed, bootstrap in (("matching", 384, 31503, 31511),
                                      ("unrestricted", 128, 31504, 31512)):
        scores = evaluate(bench, tables, kind, n, seed, bootstrap)
        print(kind, scores["stats"], flush=True)
        print({k: v["coverage"] for k, v in scores["two_thresholds"].items()}, flush=True)
        print("Gain over best fixed decision", scores["adaptive_gains"]["fixed_oracle"], flush=True)
        data[kind] = scores
    data["tape"] = bench.receipt()
    require(data["tape"]["disturbed"] == 2*192*12*(6**2+8**2)+512*12*10**2,
            "Incorrect probe budget")
    require(sources() == hashes and training == [t.export() for t in tables], "Inputs changed")
    blob = encode(data)
    if write:
        RESULT.write_bytes(blob)
    require(blob == RESULT.read_bytes(), "Report differs from replay")
    print("Reproduced", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)

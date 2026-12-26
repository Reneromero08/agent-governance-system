"""Replay the exact, blind and follow-up experiments. Writes only with --write.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from blind import run_blind
from exact import HERE, require, run_exact
from followup import run_followup

RESULT = HERE / "results.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    names = ("run.py", "predict.py", "independent.py", "exact.py", "observer.py", "panels.py",
             "blind.py", "instrument.py", "followup.py", "guard.py", "PROTOCOL.md", "FOLLOWUP.md",
             "../records.jsonl", "../../birth_of_a_distinction/world.py")
    return {name: digest(HERE / name) for name in names}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def replay(write=False):
    hashes = sources()
    original = json.loads((HERE.parent / "results.json").read_bytes())
    require(hashes["../records.jsonl"] == original["records_sha256"], "Changed source records")
    exact = run_exact()
    print("Agreement with direct comparisons", exact["agreements"], flush=True)
    blind = run_blind()
    print("Geometric matches, adjacent and shifted",
          *(blind[k]["probability_matches"]["geometric"] for k in ("adjacent", "shifted")),
          flush=True)
    second = run_followup()
    print("Pair tables", second["training"]["winners"], "matches",
          *(second[k]["matches"] for k in ("adjacent", "shifted", "odd", "breadth")), flush=True)
    require(sources() == hashes, "Inputs changed during replay")
    data = dict(sha256=hashes, exact=exact, blind=blind, followup=second)
    blob = encode(data)
    if write:
        RESULT.write_bytes(blob)
    require(blob == RESULT.read_bytes(), "Report differs from live computation")
    print("Reproduced", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    replay(p.parse_args().write)

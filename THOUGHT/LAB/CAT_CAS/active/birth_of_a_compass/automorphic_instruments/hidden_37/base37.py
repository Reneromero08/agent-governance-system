"""Shared file identities, imports and replay helpers for the 37 test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"spectral_170_178"))
from band170 import PRIMES, record, require

KNOWN = {"140_150": 112, "150_160": 122, "160_170": 126, "170_178": 109}
NEW = "178_180"
BANDS = (*KNOWN, NEW)
P = tuple(PRIMES[:11])
require(P == (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31) and PRIMES[11] == 37, "Labels")


def old(band, name):
    require(band in KNOWN, "Old band")
    return f"../spectral_{band}/{name}.json"


def pins(*names):
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in
            ("base37.py", "PROTOCOL.md", "../spectral_170_178/band170.py",
             "../five_prime_validation/cohort.py", "../inputs.py", *names)}


def load(name):
    return json.loads((HERE/name).read_bytes())


def check(name):
    data = load(name)
    require(data["sources"] == pins(*data["sources"]), f"Input drift for {name}")
    return data


def finish(name, sources, write, **data):
    require(sources == pins(*sources), "Inputs changed")
    record(HERE/name, dict(sources=sources, **data), write)


def options(doc, stages=()):
    parser = argparse.ArgumentParser(description=doc)
    if stages:
        parser.add_argument("stage", choices=stages)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gp", default="gp")
    return parser.parse_args()

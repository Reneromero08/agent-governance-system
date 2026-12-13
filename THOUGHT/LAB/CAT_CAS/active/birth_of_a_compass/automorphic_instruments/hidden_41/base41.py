"""Pinned sources and named populations for the 41/43 transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"hidden_37"))
from base37 import KNOWN, NEW as PRIOR, options, record, require
from band170 import PRIMES

NEW = "180_182"
BANDS = (*KNOWN, PRIOR, NEW)
P = tuple(PRIMES[:12])
require(P[-1] == 37 and tuple(PRIMES[12:14]) == (41, 43), "Prime order")


def folder(k):
    require(k in BANDS, "Unknown cohort")
    if k == NEW:
        return ""
    return "../hidden_37/" if k == PRIOR else f"../spectral_{k}/"


def pins(*files):
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in
            ("base41.py", "PROTOCOL.md", "../hidden_37/base37.py",
             "../spectral_170_178/band170.py", "../five_prime_validation/cohort.py",
             "../inputs.py", *files)}


def load(name):
    return json.loads((HERE/name).read_bytes())


def check(name):
    data = load(name)
    require(data["sources"] == pins(*data["sources"]), f"Stale artifact {name}")
    return data


def finish(name, src, write, **content):
    require(pins(*src) == src, "Source changed during run")
    record(HERE/name, dict(sources=src, **content), write)

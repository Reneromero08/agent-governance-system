"""Shared dependencies for the transfer test on 182 to 184.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"hidden_41"))
from base41 import P, options, require, record
from band170 import PRIMES

require(tuple(PRIMES[:15]) == (*P, 41, 43, 47), "Labels")
ARMS = ("three", "pair", "all", "zero")


def pins(*names):
    base = ("base47.py", "PROTOCOL.md", "../hidden_41/base41.py", "../hidden_37/base37.py",
            "../spectral_170_178/band170.py", "../five_prime_validation/cohort.py", "../inputs.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in (*base, *names)}


def check(name):
    data = json.loads((HERE/name).read_bytes())
    require(pins(*data["sources"]) == data["sources"], f"Stale {name}")
    return data


def finish(name, frozen, write, **content):
    require(pins(*frozen) == frozen, "Inputs changed during run")
    record(HERE/name, dict(sources=frozen, **content), write)

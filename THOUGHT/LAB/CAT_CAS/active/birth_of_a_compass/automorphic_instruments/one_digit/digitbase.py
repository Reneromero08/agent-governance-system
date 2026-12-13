"""Record exact inputs and tie-breaking rules for the one-digit study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"node_guard"))
from guardbase import P, options, record, require

COMMON = ("digitbase.py", "PROTOCOL.md", "../node_guard/guardbase.py",
          "../hidden_41/base41.py", "../hidden_37/base37.py", "../spectral_170_178/band170.py",
          "../five_prime_validation/cohort.py", "../inputs.py")
ARMS = ("none", "refit", "fixed", "two")
EXTRA = ("round2", "all")
H = 5e-7


def older(*names):
    return tuple(n if n.startswith("../") else "../node_guard/"+n for n in names)


def pins(*names):
    return {n: sha256((HERE/n).read_bytes()).hexdigest() for n in (*COMMON, *names)}


def check(name):
    doc = json.loads((HERE/name).read_bytes())
    require(pins(*doc["sources"]) == doc["sources"], "Input drift at "+name)
    return doc


def finish(name, frozen, write, **payload):
    require(frozen == pins(*frozen), "Changed inputs")
    record(HERE/name, dict(sources=frozen, **payload), write)


def micro(value):
    # Integer millionths. A tie belongs to the interval on the right.
    return (Fraction(value)*10**6 + Fraction(1, 2))//1


def digit(value, center):
    require(micro(value) == center, "Incorrect coarse interval")
    reply = (Fraction(value)*10**7 - 10*center + 5)//1
    require(0 <= reply <= 9, "Not a decimal digit")
    return reply


def midpoint(center, reply):
    require(type(center) is int and type(reply) is int and 0 <= reply <= 9, "Illegal reply")
    return (20*center + 2*reply - 9)/20_000_000


def seven(value, center):
    require(micro(value) == center, "Incorrect coarse interval")
    return (Fraction(value)*10**7+Fraction(1, 2))//1-10*center

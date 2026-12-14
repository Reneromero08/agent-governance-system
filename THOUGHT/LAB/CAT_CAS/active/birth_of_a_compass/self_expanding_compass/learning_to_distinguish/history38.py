"""Expose past purchased replies, without giving the learner a family name.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 37 proposals, actual paid answers, equality and an opaque addition oracle
VERIFICATION INPUTS: pinned transcripts, grades and unused examples kept by an external grader
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
import json
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from random import Random
import sys

from sensor import require, Unavailable

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "learning_to_compose_proofs"
sys.path.insert(1, str(PREV))
from unseen import make
from program import propose, decode

SCORED = "68b585036087ba00dbe2c1a685b00284daf6a2aff9fb5f9e4d0576d284078a49"
PAID = "7fd771b7dbb557041d6f699f9d25b54c8ea4ac1ce6bd22274d5174a2c4b43baa"


def read(name, pin):
    blob = (PREV/name).read_bytes()
    require(sha256(blob).hexdigest()==pin, "changed "+name)
    return json.loads(blob)["geometry"]["coordinates"]


def pool(offers, q, code):
    recipe = decode(code)[1][-1]//2
    it = [propose(g, q, recipe) for g in offers]
    return list(dict.fromkeys(x[0] for b in zip_longest(*it) for x in b if x is not None))


def channel(values, operation, seed, available=True):
    # Use independent random handle namespaces, including for unseen sums.
    # The number of slots is visible. Group size and raw values are hidden.
    r = Random(seed)
    labels = {0: 0}
    inverse = {0: 0}

    def token(value):
        if value not in labels:
            z = r.getrandbits(60)
            while z in inverse:
                z = r.getrandbits(60)
            labels[value] = z
            inverse[z] = value
        return labels[value]

    def combine(a, b):
        if not available:
            raise Unavailable
        combine.calls += 1
        return token(operation(inverse[a], inverse[b]))

    combine.calls = 0
    return tuple(map(token, values)), combine


def port(row, q, seed, available=True):
    op = (lambda a, b: (a+b)%q) if q else (lambda a, b: a^b)
    return channel(row, op, seed, available)


def replay(code):
    d = read("allocation.holo", SCORED)
    require(d["training"]==PAID and code==read("payoff.holo", PAID)["code"], "old policy")
    examples = []
    for name in ("shift5", "graph", "clock"):
        for record in d["panels"][name]:
            p = make(name, record["index"])
            rows = pool(p.offers, p.q, code)
            raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            require(sha256(raw).hexdigest()==record["pool"], "pool drift")
            for j, label, price in record["arms"]["reward"]["log"]:
                # Read the old receipt only. No fresh grading here.
                row, op = port(rows[j], p.q, 3800800+len(examples))
                examples.append((row, op, label is not None))
    return examples

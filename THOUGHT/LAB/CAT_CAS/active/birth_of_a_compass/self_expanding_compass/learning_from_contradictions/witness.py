"""Construct 16-equation refutations, including all one-bit folds.

FRAME: calibration
CONSTRUCTION INPUTS: a source map or a new candidate
VERIFICATION INPUTS: addresses evaluated in the proposed quotient
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
import hashlib
import itertools
import json
from functools import lru_cache, reduce
from operator import xor
from pathlib import Path

from cycles import require, slot

PEER = (Path(__file__).resolve().parents[2] / "neon_compass_aids"
        / "knowability_bridge" / "compass_autonomous_wall3_loop")
SOURCE = "3252c8e8a4359e064a72008fe30779f2d078a24aa5d96cfba8cbb006d789e912"


def reference():
    raw = PEER.with_name(PEER.name + "_results.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE, "source changed")
    blocks = json.loads(raw)["round6_recompiled_i4_i5_breakthrough_s11"]["shift_cols"]
    cols = sum(blocks, [])
    require(len(cols) == 16 and max(cols) < 2048
            and len(sums(cols)) == 2048, "reference dimensions")
    return cols


def sums(vectors):
    space = [0]
    for x in vectors:
        space.extend([y ^ x for y in space])
    return set(space)


def apply(cols, word):
    s = 0
    while word:
        bit = word & -word
        s ^= cols[bit.bit_length()-1]
        word ^= bit
    return s


def independent(k, taken=(), space=(0,)):
    if len(taken) == k:
        yield taken
        return
    for x in range(1, 16):
        if x not in space:
            yield from independent(k, taken + (x,), space + tuple(y ^ x for y in space))


@lru_cache(None)
def templates():
    by_word = {}
    for k in range(1, 5):
        directions = tuple(independent(k))
        for anchor in range(5):
            others = [j for j in range(5) if j != anchor]
            for js in itertools.combinations(others, k):
                for vs in directions:
                    w = reduce(xor, (slot(j, v) ^ slot(anchor, v)
                                     for j, v in zip(js, vs)))
                    by_word.setdefault(w, [anchor, list(js), list(vs)])
    return by_word


def folded(cols):
    winners = {}
    for w, proof in templates().items():
        delta = apply(cols, w)
        require(delta, "refuted positive control")
        winners.setdefault(delta, proof)
    require(sorted(winners) == list(range(1, 2048)), "missing fold")
    return [winners[d] for d in range(1, 2048)]


def rejected(space):
    """Separation oracle for fresh maps. Absence of a proof is inconclusive."""
    bank = templates()
    return next((bank[x] for x in sorted(space) if x in bank), None)


def replay(cols, proof, delta=0):
    """Expand a short proof and check parity on actual readout addresses."""
    anchor, js, vs = proof
    require(sorted(set(js + [anchor])) == sorted(js + [anchor])
            and len(js) == len(vs) and 1 <= len(js) <= 4, "directions")
    labels = js + [j for j in range(5) if j != anchor and j not in js]
    basis = vs.copy()
    for v in (1, 2, 4, 8):
        if v not in sums(basis):
            basis.append(v)
    require(len(basis) == 4 and len(sums(basis)) == 16, "basis")
    x = [apply(basis, m) for m in range(16)]
    shifts = [apply(cols, slot(j, v)) for j, v in zip(labels, basis)]
    r = [apply(shifts, m) for m in range(16)]
    pairs = []
    require(x.count(15) == 1, "odd target")
    for j in range(5):
        toggle = (1 << len(js))-1 if j == anchor else 1 << labels.index(j)
        edges = [(m, m ^ toggle) for m in range(16) if m < (m ^ toggle)]
        addresses = [u ^ apply(cols, slot(j, t)) for u, t in zip(r, x)]
        require(all(addresses[a] ^ addresses[b] in (0, delta) for a, b in edges),
                "unpaired address")
        pairs.append(edges)
    return x, pairs

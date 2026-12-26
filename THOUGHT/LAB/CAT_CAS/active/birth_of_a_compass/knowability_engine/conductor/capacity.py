"""Exact illustration of the counting theorem, separate from blind measurement.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from math import log2
import json
from pathlib import Path
import sys


def count():
    # All prime subsets for the fixed class-character field D=-39,
    # retaining one state for each (index, number of selected primes).
    states = Counter({(1, 0): 1})
    rows = []
    for q in range(5, 98):
        if 39 % q == 0 or any(q % d == 0 for d in range(2, q)):
            continue
        chi = 1 if pow(-39, (q-1)//2, q) == 1 else -1
        take = {(h*(q-chi), k+1): v for (h, k), v in states.items()}
        states.update(take)
        n = len(rows)+1
        size = 2**n
        if sum(states.values()) != size:
            raise ArithmeticError("lost subset")
        largest = max(states.values())
        residual = sum(v*log2(v) for v in states.values())/size
        rows.append(dict(q=q, N=n, conductors=size, patterns=len(states),
                         largest=largest, worst_bit_floor=(largest-1).bit_length(),
                         mean_remaining_bits=round(residual, 9)))
    return rows


if __name__ == "__main__":
    data = count()
    path = Path(__file__).with_name("capacity.json")
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("counting drift")
    print(data[-1])

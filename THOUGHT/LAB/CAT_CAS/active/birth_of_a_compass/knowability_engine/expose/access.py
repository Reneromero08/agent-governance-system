"""Freeze decisions using discrete operators without any signal evaluations.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: prime-index spatial actions or shell adjacency, costs.
VERIFICATION INPUTS: none. Independent checks come after the forecast.
"""
from hashlib import sha256
from itertools import product
import json
from math import comb, gcd, prod
from pathlib import Path
from random import Random
import sys
import numpy as np

from learner import joint, search

HERE = Path(__file__).resolve().parent
for sub in ("companion", "conductor"):
    sys.path.insert(0, str(HERE.parent/sub))
from bank import prime, forms, count, check
from derive import reduce_form

FIELDS = [467, 659, 607, 439, 991, 919, 503, 4027, 37363]
CUBES = [(4,), (4, 3)]


def actions(d):
    fs = forms(d)
    primes = [next(p for p in range(3, 257) if prime(p) and d % p and count(g, p))
              for g in fs[1:]]
    ops = []
    for p in primes:
        action = []
        for a, b, c in fs:
            lines = [(a, b*p, c*p*p)]
            lines += [(a*p*p, (2*a*j+b)*p, a*j*j+b*j+c) for j in range(p)]
            neighbors = [reduce_form(*(s//p for s in v)) for v in lines if gcd(*v) == p]
            check(len(neighbors) == 2, (d, p))
            action.append([neighbors.count(t) for t in fs])
        ops.append(action)
    return ops, primes, primes


def choose(n, k):
    return 0 if k < 0 or k > n else comb(n, k)


def cube(dims):
    states = list(product(*(range(d+1) for d in dims)))
    moves, costs, ops = [], [], []
    for axis, d in enumerate(dims):
        for step in range(1, d+1):
            A = []
            for state in states:
                row = [0]*len(states)
                wt = state[axis]
                for j in range(step+1):
                    val = choose(wt, j)*choose(d-wt, step-j)
                    if val:
                        target = list(state)
                        target[axis] += step-2*j
                        row[states.index(tuple(target))] += val
                A.append(row)
            ops.append(A)
            moves.append([axis, step])
            costs.append(comb(d, step))
    return ops, moves, costs


def inputs(spec):
    ops, moves, costs = actions(spec) if isinstance(spec, int) else cube(spec)
    rng = Random(864701 + sum(costs))
    order = list(range(len(ops)))
    sites = list(range(len(ops[0])))
    rng.shuffle(order)
    rng.shuffle(sites)
    mat = np.array(ops, dtype=int)[order][:, sites, :][:, :, sites]
    return mat, [moves[i] for i in order], [costs[i] for i in order], sites


def fit(spec, memory):
    matrix, moves, costs, sites = inputs(spec)
    sig = joint(matrix)
    primary = search(sig, costs, memory)
    cold = search(sig, costs)
    check(primary["selected"] == cold["selected"], "changed minimum")
    # Numeric signatures are only a proposal for binding to the exact audit.
    return dict(spec=spec, permutation=sites, moves=moves, costs=costs,
                bank=sha256(matrix.astype("<i8").tobytes()).hexdigest(),
                proposed=np.rint(sig*10**9).astype(int).tolist(), memory=memory,
                cold=cold["work"], **primary)


def forecast():
    out = []
    memory = None
    for spec in FIELDS+CUBES:
        e = fit(spec, memory)
        if not out:
            memory = e["degree"]
        print(spec, "ID", [e["moves"][j] for j in e["identify"]],
              "safe", [e["moves"][j] for j in e["selected"]],
              "cuts", len(e["cuts"]), "reuse", e["via_memory"], flush=True)
        out.append(e)
    return out


if __name__ == "__main__":
    path = HERE/"forecast.json"
    text = json.dumps(forecast(), separators=(",", ":"))+"\n"
    if sys.argv[1:] == ["--seal"]:
        with path.open("x") as f:
            f.write(text)
    elif sys.argv[1:] != ["--check"] or text != path.read_text():
        raise ValueError("forecast drift")

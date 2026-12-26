"""Physical source: positive-temperature integer Gaussian sums, no dual step.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: arithmetic sources. Only traces are released to observer.py.
VERIFICATION INPUTS: CatOS lesson comparison. No test-time score or fitted cutoffs.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import gcd, sqrt, floor
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for folder in ("companion", "conductor", "epstein"):
    sys.path.insert(0, str(HERE.parent/folder))
from bank import forms, mass, check
from derive import reduce_form
from panel import catos, derivative, invert

CASES = [(47, 5), (47, 7), (79, 5), (103, 7), (127, 11),
         (131, 5), (179, 7), (227, 7), (47, 25), (47, 35)]
TIMES = 2.0**(np.arange(-144, 49)/8)
R, S = (sqrt(5)-1)/2, (-1-sqrt(5))/2
MIX = {"Z": (1, 2, 2), "A": (1, R, S), "B": (1, S, R), "P": (1, 0, 0)}


def divisors(f):
    return [n for n in range(1, f+1) if f % n == 0]


def factors(f):
    for p in range(2, f+1):
        while f % p == 0:
            yield p
            f //= p


def descend(g, p):
    a, b, c = g
    possible = [(a, b*p, c*p*p)]
    for j in range(p):
        possible.append((a*p*p, p*(2*a*j+b), a*j*j+b*j+c))
    return [reduce_form(*t) for t in possible if gcd(*t) == 1]


@lru_cache(None)
def groups(d, f):
    parents = forms(d)
    check(tuple(map(mass, parents)) == (1, 2, 2), "cyclic five")
    out = []
    for parent in parents:
        rows = [parent]
        for p in factors(f):
            rows = [g for v in rows for g in descend(v, p)]
        out.append(Counter(rows))
    check(set().union(*out) == set(forms(d*f*f)), "incomplete child list")
    return out


def weights(d, f, key):
    if key == "single":
        return {forms(d*f*f)[0]: 1.}
    return {g: w*mult for sub, w in zip(groups(d, f), MIX[key], strict=True)
            for g, mult in sub.items()}


@lru_cache(None)
def thermal(g):
    # 4a Q(x,j)=(2ax+bj)^2+(4ac-b^2)j^2. Sum two ordinary real
    # Gaussians with residue 2ax+bj == bj mod 2a. No Poisson formula.
    a, b, c = g
    mod = 2*a
    neg = (-np.arange(mod)) % mod
    idx = (b*np.arange(mod)) % mod
    def axis(v):
        size = 1+floor(sqrt(48/v[0]))
        k = np.arange(size, dtype=np.int64)
        sq, residue = k*k, k % mod
        table = np.empty((len(v), mod))
        cost = 0
        for i, y in enumerate(v):
            stop = 1+floor(sqrt(48/y))
            pos = np.bincount(residue[:stop], weights=np.exp(-y*sq[:stop]), minlength=mod)
            table[i] = pos+pos[neg]
            table[i, 0] -= 1
            cost += stop
        return table, cost
    u, m = axis(TIMES/(4*a))
    v, n = axis(TIMES*((4*a*c-b*b)/(4*a)))
    arr = ((u[:, idx]*v).sum(axis=1)-1)/2
    arr.flags.writeable = False
    return arr, m+n


@lru_cache(None)
def stream(d, f, key):
    return sum(w*thermal(g)[0] for g, w in weights(d, f, key).items()).tolist()


def lessons():
    source = catos(256)
    rows, diffs = [], []
    for k in (2, 3):
        series = invert(derivative(source, k), list(range(1, 257)))
        obs = thermal((1, 0, k))[0]
        # At y >= 1/4 the 256-term truncation is negligible at this precision.
        predicted = np.exp(-np.outer(TIMES[-65:], np.arange(1, 257)))@series
        err = float(max(abs(predicted-obs[-65:])))
        check(err < 1e-11, "CatOS lesson mismatch")
        diffs.append(err)
        rows.append(obs.tolist())
    return rows, diffs


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def observer(requests):
    raw = "\n".join(map(encode, requests))+"\n"
    run = subprocess.run([sys.executable, "-I", "-B", str(HERE/"observer.py")],
                         text=True, input=raw, capture_output=True, check=True, timeout=90)
    check(raw == "\n".join(map(encode, requests))+"\n", "request drift")
    output = [json.loads(x) for x in run.stdout.splitlines()]
    check(len(requests) == len(output), "missing decision")
    return output, sha256(raw.encode()).hexdigest()


def acquire():
    rows, diffs = lessons()
    (rule,), lesson_hash = observer([{"lessons": rows}])
    labels, requests, used = [], [], {(1, 0, 2), (1, 0, 3)}
    for d, f in CASES:
        for layer in (1, f):
            used.update(forms(d*layer*layer))
        for u in MIX:
            for v in (*MIX, "single"):
                labels.append((d, f, u, v))
                requests.append(dict(rule=rule, pair=[stream(d, 1, u), stream(d, f, v)]))
    forecasts, digest = observer(requests)
    cost = dict(forms=len(used), heat_values=len(used)*len(TIMES),
                streams=stream.cache_info().currsize, samples=len(TIMES),
                exponential_terms=sum(thermal(g)[1] for g in used))
    return dict(rule=rule, calibration_errors=diffs, lesson_hash=lesson_hash,
                input_hash=digest, cost=cost, cases=list(zip(labels, forecasts, strict=True)))

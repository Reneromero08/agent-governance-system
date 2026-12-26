"""Certify a sparse separator using only E3 input sets.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: E3 laws, rational error bounds and a signed degree-two library.
VERIFICATION INPUTS: none. No rotor simulator or panel is imported.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
import json
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"trace"))
from design import phase

NAMES = ["X", "Y", "X^2", "XY", "Y^2"]


def mul(x, y):
    zz = [a*b for a in x for b in y]
    return min(zz), max(zz)


def square(x):
    lo, hi = mul(x, x)
    return max(0, lo), hi


def features(x, y):
    return x, y, square(x), mul(x, y), square(y)


def score(coeffs, x, y):
    return sum(c*t for c, t in zip(coeffs, (x, y, x*x, x*y, y*y), strict=True))


def solve():
    active = {}
    for size in (1, 2):
        for indices in combinations(range(5), size):
            for signs in product((-1, 1), repeat=size):
                rule = [0]*5
                for i, sign in zip(indices, signs, strict=True):
                    rule[i] = sign
                active[tuple(rule)] = Q(100)
    total = len(active)
    cases = 0

    def require_sign(x, y, sign):
        z = features(x, y)
        for rule in tuple(active):
            v = sum(min(sign*c*lo, sign*c*hi) for c, (lo, hi) in zip(rule, z, strict=True) if c)
            if v <= 0:
                del active[rule]
            else:
                active[rule] = min(active[rule], v)

    for row in json.loads((HERE.parent/"trace"/"forecast.json").read_text()):
        ex, ey = Q(row["low_error"]), Q(row["high_error"])
        d = {"wave": 1, "gas": 2}[row["kind"]]
        require_sign((-ex, ex), (d-ey, d+ey), 1)
        for i in range(-512, 512):
            u, v = Q(i, 256), Q(i+1, 256)
            lower, upper = square((u, v))
            require_sign((u-ex, v+ex), (lower-d-ey, upper-d+ey), -1)
            cases += 1
    # The phase routine takes log frequencies. Exponential encoding
    # supplies the physical spectral rates 1, 9, 4 without changing it.
    time, _, height = phase(math.exp(1), math.exp(9), math.exp(4))
    rules = [dict(coefficients=list(r), slack=str(v)) for r, v in active.items()]
    return dict(tested=total, original_cells=cases, restricted_cells=2,
                features=NAMES, certified=rules, time=time, signed=height)


if __name__ == "__main__":
    obj = solve()
    print(obj)
    dst = HERE/"retained.json"
    if sys.argv[1:] == ["--record"]:
        with dst.open("x") as fp:
            fp.write(json.dumps(obj, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or obj != json.loads(dst.read_text()):
        raise ValueError("retention mismatch")
    if len(obj["certified"]) != 1:
        raise ValueError("no unique rule")

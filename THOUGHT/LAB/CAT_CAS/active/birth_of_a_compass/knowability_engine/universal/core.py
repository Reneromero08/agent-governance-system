"""Exact scales and receipts for a seven-atom sparse measurement.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import sys
import json
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
ATOM = tuple(range(7))
S, E, U = 1 << 68, 1 << 32, 1 << 48


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def emit(tag, data):
    p = ROOT / (tag+".json")
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)+"\n"
    if sys.argv[1:] == ["--record"]:
        with p.open("x") as f:
            f.write(text)
    else:
        require(sys.argv[1:] == ["--check"] and p.read_text() == text, tag+" drift")


def load(tag):
    return json.loads((ROOT / (tag+".json")).read_text())


def pin(tag):
    return sha256((ROOT / (tag+".json")).read_bytes()).hexdigest()


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def channels(rows):
    return [[F(v,S) for v in part] for row in rows for part in zip(*row)]


def radii(A):
    bounds = []
    for a,b in zip(A[::2],A[1::2]):
        # Positive mixture, complex disk, plus public center error per coordinate.
        top = max([F(1)]+[abs(x)+abs(y)+F(2,S) for x,y in zip(a,b)])
        bounds.extend([top/E+F(1,S)]*2)
    return bounds

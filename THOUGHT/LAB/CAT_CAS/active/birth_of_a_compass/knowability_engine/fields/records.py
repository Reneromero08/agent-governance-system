"""Canonical receipt I/O and pricing for E18.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
import json
import sys
from hashlib import sha256
from itertools import combinations

ROOT = Path(__file__).resolve().parent
S,U,E,H = 1<<68,1<<48,1<<32,1<<51
sizes = (17,11,9,4,11,20,17)
groups = tuple(i for i,n in enumerate(sizes) for _ in range(n))
triples = list(combinations(range(7),3))
supports = [tuple(i for i,g in enumerate(groups) if g in tri) for tri in triples]
big = max(range(len(supports)),key=lambda k:len(supports[k]))


def require(ok,msg):
    if not ok:
        raise ArithmeticError(msg)


def pin(tag):
    return sha256((ROOT/(tag+".json")).read_bytes()).hexdigest()


def load(tag):
    return json.loads((ROOT/(tag+".json")).read_text())


def emit(tag,value):
    data = json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    file = ROOT/(tag+".json")
    if sys.argv[1:] == ["--record"]:
        with file.open("x") as f:
            f.write(data)
    else:
        require(sys.argv[1:]==["--check"] and file.read_text()==data,tag+" drift")


def operator():
    rows = load("waves")["rows"]
    # Bound each coordinate of a reading about the stored centers, units 1/S.
    err = []
    for a,b in zip(rows[::2],rows[1::2]):
        peak = max([S]+[abs(x)+abs(y)+2 for x,y in zip(a,b)])
        err += [(peak+E-1)//E+1]*2
    return rows,err


def indices(last):
    return list(range(52))+([2*last-2,2*last-1] if last else [])

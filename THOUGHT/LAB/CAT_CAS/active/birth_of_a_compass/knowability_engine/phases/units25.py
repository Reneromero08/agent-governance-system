"""Finite response and gamma menu. All wave centers share the same unit.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
import sys
import json
from hashlib import sha256
from math import isqrt

HERE=Path(__file__).resolve().parent
S=2**68
EPS=S//2**16
N=16
TRAIN=list(range(151,175))
TEST=list(range(175,183))
DS=[23,31,47,71,79,103]


def prime(n):
    return n>1 and all(n%k for k in range(2,isqrt(n)+1))


QS=[q for q in range(359,504) if prime(q)]
MENU=["Q"+str(q) for q in QS]+["C"+str(d) for d in DS]


def primes():
    return [k for k in range(1000001,1002000,2) if prime(k)][:64]


def need(ok,detail):
    if not ok:
        raise ValueError(detail)


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def pin(file):
    return sha256((HERE/file).read_bytes()).hexdigest()


def save(name,payload):
    path=HERE/(name+".json")
    data=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(data)
    else:
        need(sys.argv[1:]==["--check"] and path.read_text()==data,name+" drift")


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

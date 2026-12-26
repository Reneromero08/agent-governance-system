"""E24 deterministic records and integer units.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
import sys
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
N=34
S=2**68
T=2**36
EPS=S//(2**32)
TOL=S//(2**16)


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def pin(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def save(name,payload):
    p=HERE/(name+".json")
    data=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if sys.argv[1:]==["--record"]:
        with p.open("x") as f:
            f.write(data)
    else:
        need(sys.argv[1:]==["--check"] and p.read_text()==data,name+" mismatch")


def dot(u,v):
    return sum(x*y for x,y in zip(u,v,strict=True))


def rounded(num,den):
    return (2*num+den)//(2*den)

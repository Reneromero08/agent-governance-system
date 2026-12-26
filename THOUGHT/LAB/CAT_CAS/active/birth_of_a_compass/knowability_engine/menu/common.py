"""Shared price, labeling and exact record format for E16.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
import sys
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"conductor"))
from bank import check,prime,forms
S=1<<68
T=1<<48
U=1<<44
O=1<<48
E=1<<32
H=1<<52


def panels():
    for start in (256,512):
        ds=[n for n in range(start+7,2*start,8) if prime(n)][:3]
        check(len(ds)==3,"panel size")
        yield "gas"+str(start),ds
    yield "walk",[11,13,17]


def labels(tag,ds):
    if tag=="walk":
        return [[d,j] for d in ds for j in range(1,(d+1)//2)]
    out=[]
    for d in ds:
        fs=forms(d)
        check(all(0<b<a<c for a,b,c in fs[1:]),"inverse pairs")
        out.extend([d,i] for i in range(1,len(fs)))
    return out


def encode(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"


def read(name):
    return json.loads((HERE/(name+".json")).read_text())


def pin(name):
    return sha256((HERE/(name+".json")).read_bytes()).hexdigest()


def save(name,data):
    path=HERE/(name+".json")
    value=encode(data)
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(value)
    else:
        check(sys.argv[1:]==["--check"] and path.read_text()==value,name+" drift")

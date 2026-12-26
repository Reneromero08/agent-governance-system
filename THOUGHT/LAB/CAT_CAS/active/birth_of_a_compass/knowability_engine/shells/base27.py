"""Units and release bindings.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
import json
from pathlib import Path
from hashlib import sha256
from flint import arb as R,acb as C,ctx
ctx.threads=1
ctx.prec=416
HERE=Path(__file__).resolve().parent
S=2**112
U=2**160
EPS=U//2**16
JMAX=144


def need(ok,detail):
    if not ok:
        raise ValueError(detail)


def pin(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def save(name,obj):
    f=HERE/(name+".json")
    text=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if sys.argv[1:]==["--record"]:
        with f.open("x") as fd:
            fd.write(text)
    else:
        need(sys.argv[1:]==["--check"] and f.read_text()==text,name+" drift")


def up(z):
    return int((z*U).abs_upper().ceil().unique_fmpz())+1


def nearest(z,s):
    return int((z.mid()*s+R(1)/2).floor().unique_fmpz())


def pack(x):
    v=nearest(x,U)
    e=up(x-R(v)/U)
    need(abs(x*U-v)<e,"rounding")
    return [v,e]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

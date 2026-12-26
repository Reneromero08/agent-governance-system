"""Read and verify canonical receipts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
import sys
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent
S=1<<68
E=1<<32


def need(test,message):
    if not test:
        raise ValueError(message)


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def pin(file):
    return sha256((HERE/file).read_bytes()).hexdigest()


def save(name,data):
    dest=HERE/(name+".json")
    s=json.dumps(data,allow_nan=False,separators=(",",":"),sort_keys=True)+"\n"
    if sys.argv[1:]==["--record"]:
        with dest.open("x") as f:
            f.write(s)
    else:
        need(sys.argv[1:]==["--check"] and dest.read_text()==s,name+" drift")

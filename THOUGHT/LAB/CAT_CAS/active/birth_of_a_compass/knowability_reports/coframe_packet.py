"""Restore the classified full13 packet without changing its sealed bytes.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "training": "8a931baee4a941272d1fe2d1aceda20afeb5a7236eabcf9cdfbb7d9ba066a6c8",
    "tree11": "f51480fbf239a0b8ee93488c1c7d155756c2de36036020df7f83b8b8f8ef8ff8",
    "mesh12": "08aa2f83d1605ac14dc026f4ccc1376b0aab94fb3b2a52481c33463b2a7a5732",
    "full13": "1dddf5c9d1a22f3c8683b15427d0fb2a5c400043a51454530054a2373f17eb18"
}

def restore(label, expected):
    obj = json.loads((ROOT/('coframe_'+label+'.packet.json')).read_bytes())
    raw = json.dumps(obj['holo'],sort_keys=True,separators=(',',':')).encode()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(label+' packet mismatch')
    path = ROOT/('coframe_'+label+'.holo')
    if not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError(label+' local packet differs')
    print(expected,label,'restored bytes verified')


if __name__=='__main__':
    for label, expected in PINS.items():
        restore(label, expected)

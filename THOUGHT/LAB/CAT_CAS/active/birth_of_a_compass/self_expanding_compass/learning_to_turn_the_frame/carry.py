"""Reuse the sealed two-edit interpreter and isolate all new artifacts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'learning_to_bound_search'
sys.path.insert(0,str(OLD))
from journal import pack,digest,ident,check,transition,envelope,open_record

KIND = 'compass.reversible_views.'


def seal(name,mode,record):
    check(mode in ('record','check'),'Bad mode')
    obj = json.loads(pack(record))
    raw = envelope(KIND+name,obj,[transition({},obj,'preserve aliases',0)],
                   'observe only through reversible words')
    check(open_record(raw,digest(raw),KIND+name)==obj,'Roundtrip')
    path = ROOT/name
    if mode=='record' and not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    check(raw==path.read_bytes(),'Replay changed '+name)
    print(name,digest(raw),len(raw),flush=True)
    return digest(raw)


def recover(name,pin):
    return open_record((ROOT/name).read_bytes(),pin,KIND+name)


def hashes(*names):
    return {k:digest((ROOT/k).read_bytes()) for k in names}

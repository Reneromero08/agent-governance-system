"""Common packet reader and reversible handoff for probe construction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'learning_to_turn_the_frame'
sys.path.insert(0,str(PREVIOUS))
from carry import digest,ident,check,pack,transition,envelope,open_record

KIND = 'compass.generate_question.'


def source(*names):
    return {k:digest((ROOT/k).read_bytes()) for k in names}


def emit(name,mode,record):
    check(mode in ('check','record'),'Unknown mode')
    canonical = json.loads(pack(record))
    raw = envelope(KIND+name,canonical,[transition({},canonical,'learn observation',0)],
                   'retain the partition and all unexamined outcomes')
    pin = digest(raw)
    check(open_record(raw,pin,KIND+name)==canonical,'Failed restoration')
    path = ROOT/name
    if mode=='record' and not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    check(path.read_bytes()==raw,'Changed '+name)
    print(name,pin,len(raw),flush=True)
    return pin


def load(name,pin):
    return open_record((ROOT/name).read_bytes(),pin,KIND+name)

"""Carry calibration records through the inherited .holo loan.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from geometry import envelope,open_record,transition
from ledger import check,digest,ident,pack

KIND = 'compass.search_cost.'


def source(*names):
    return {s:digest((HERE/s).read_bytes()) for s in names}


def emit(name,mode,obj):
    check(mode in ('record','check'),'Use check or record')
    name = str(name)
    path = HERE/name
    data = json.loads(pack(obj))
    raw = pack(data)+b'\n'
    if name.endswith('.holo'):
        raw = envelope(KIND+name,data,[transition({},data,'retain alternatives',0)],
                       'carry remaining hypotheses and the learned program')
        check(open_record(raw,digest(raw),KIND+name)==data,'Loan failure')
    if mode=='record' and not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    check(path.read_bytes()==raw,'Changed '+name)
    print(name,digest(raw),len(raw),flush=True)
    return digest(raw)


def load(name,pin):
    raw = (HERE/name).read_bytes()
    check(digest(raw)==pin,'Unpinned record '+name)
    if name.endswith('.holo'):
        return open_record(raw,pin,KIND+name)
    return json.loads(raw)

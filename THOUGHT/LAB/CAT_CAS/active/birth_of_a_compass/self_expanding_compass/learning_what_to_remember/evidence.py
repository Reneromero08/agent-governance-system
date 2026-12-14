"""Read the inherited interpreter and protect the new evidence with a dirty loan.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
OLDER = ROOT.parent/'learning_to_reconsider'
sys.path.insert(1,str(OLDER))
from archive import check,ident,digest,pack,transition,open_record,envelope,source as previous
from acceptance import accepts


PINS = {
    'archive.py':'53e8b2ba82d6f428e8097fe2d660ee4a1835cc0d68fb0e7e712e86cd6666cba9',
    'decision_cold.py':'0da78079a35b14a5aee8db3747e1bb8f234f8ceb89586f5a3427de91ff0dfdf1',
    'acceptance.py':'d1f3bc732343aaec5d17812ac3b926ef78857ddd48aff2f8252d3b8077bf7b53',
    'transfer_banks.py':'c7f28a3ee3dea2790988a0052dd89a2b687dc22ee37528f7e7b8b7d1c8df82e3',
}
check(previous(*PINS)==PINS,'Different reader interface')
KIND = 'compass.memory.'


def source(*names):
    return {n:digest((ROOT/n).read_bytes()) for n in names}


def take(name,pin):
    return open_record((ROOT/name).read_bytes(),pin,KIND+name)


def seal(name,mode,obj):
    check(mode in ('check','record'),'Unknown mode')
    item = json.loads(pack(obj))
    raw = envelope(KIND+name,item,[transition({},item,'retain calibration ambiguity',0)],
                   'preserve unresolved pairs and issued decisions')
    pin = digest(raw)
    check(open_record(raw,pin,KIND+name)==item,'Corrupt calibration')
    path = ROOT/name
    if mode=='record' and not path.exists():
        with path.open('xb') as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,'Changed receipt '+name)
    print(name,pin,len(raw),flush=True)
    return pin

"""Immutable reader lineage and reversible records for search interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'learning_to_build_questions'
sys.path.insert(0,str(OLD))
from probe_history import check,digest,ident,envelope,transition,open_record,pack


def source(*names):
    return {n:digest((HERE/n).read_bytes()) for n in names}


PINS = {
    'slots_new.py':'34cf9c4b28220fbc21b68f67e8333ad416685d6452cefb5135137da7e40d668e',
    'stop_search.py':'30a1a86dcbb5d29c3873d92d95add12d0266e1fc7a9869f314ed7aed5e38dd48',
    'compose_probe.py':'c701ca80ecf871deacc7b1337232f89ef99823b8842816dcfac62be95d3009cf',
    'deploy_menu.py':'555ab280917811f79675ed1b7e4f80ffb2738f2a0012a7d240a4cf0cfdaa69a0',
    'path_cost.py':'7ebe840b1be97f90988763dfc75a632abd4dee9bf1a73034f5e05fc60f4c38de',
    'recover_menu.py':'3436e9812d544927301551671b571fe477dac240bdb4459a9b49bb53758f7401',
    'recover_stop.py':'60e51748b29f6b50bea3c28a4f8eefcd5c1dd85f13bfca75a51548c3fc3d21c3',
    'probe_history.py':'478d67efec5598d7eb2874907244f52627e3d5ceeb5f4abc95180f10963eab09',
}
check(all(digest((OLD/n).read_bytes())==v for n,v in PINS.items()),'Earlier interpreter changed')

KIND = 'compass.reconsider.'


def load(name,pin):
    return open_record((HERE/name).read_bytes(),pin,KIND+name)


def emit(name,mode,obj):
    check(mode in ('check','record'),'Invalid mode')
    canonical = json.loads(pack(obj))
    blob = envelope(KIND+name,canonical,[transition({},canonical,'carry search alternatives',0)],
                    'retain unresolved branches and all candidate revisions')
    pin = digest(blob)
    check(open_record(blob,pin,KIND+name)==canonical,'Loan failure')
    path = HERE/name
    if mode=='record' and not path.exists():
        with path.open('xb') as dst:
            dst.write(blob)
    check(path.read_bytes()==blob,'Receipt changed '+name)
    print(name,pin,len(blob),flush=True)
    return pin

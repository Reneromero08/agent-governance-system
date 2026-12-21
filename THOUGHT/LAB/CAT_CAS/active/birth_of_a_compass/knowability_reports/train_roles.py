"""Replay prior payment learning. Filter inputs before fitting the operation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train_roles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem
"""
from pathlib import Path
import sys
import json
from access import Pilot
from audit_reference import Lab,load_law,worlds
from roles import fit


def learn():
    pilot = Pilot(load_law())
    tables = []
    paid = reads = ops = 0
    for panel,i,stocks,w in worlds():
        if panel!='teach':
            break
        r = pilot.enter(Lab(w,stocks),stocks)
        table = r['model']
        tables.append((table['table'],table['stocks']))
        paid += len(r['activated'])-1
        reads += r['reads']
        ops += r['operations']
    assert len(tables)==216
    return dict(native=fit(tables),reverse=fit(tables,True),
                teaching=[paid,reads,ops],literal=pilot.memory)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['check'],['record']):
        raise SystemExit('record or check with assertions enabled')
    d = learn()
    path = Path(__file__).with_name('role_law.json')
    text = json.dumps(d,indent=2)+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(text)
    assert path.read_text()==text
    print(d)

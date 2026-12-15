"""Generate a calendar without consuming any additional real records.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
import sys
import json
import subprocess
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"generating_its_own_tests"
sys.path.insert(1,str(PARENT))
import source57 as base
from source57 import require,pin,checksum,WINDOW,HORIZON
from run57 import files as older,READER as PREVIOUS
from receipt52 import inspect

seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),teacher={k:pin(HERE/k) for k in
        ("source58.py","induct58.py","returns58.py","calendar58.py")})


def fit(mode):
    from seventeenth57 import load
    *_,level,feature,learner,params,tag = load()
    require(tag==PREVIOUS,"parent")
    response = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct58.py")],
                input=json.dumps([level]),capture_output=True,text=True)
    require(response.returncode==0,response.stderr[:1300])
    study = json.loads(response.stdout)
    print("lesson",study["program"],study["work"],flush=True)
    seal("school58",dict(reader=tag,study=study,level=level,inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])

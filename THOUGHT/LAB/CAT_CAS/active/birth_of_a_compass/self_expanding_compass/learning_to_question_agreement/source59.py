"""An isolated teacher gets an empty request. No clock instances or controller traces.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
import sys
import json
import subprocess
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_test_its_clock"
sys.path.insert(1,str(PARENT))
import source58 as base
from source58 import require,pin,checksum,WINDOW,HORIZON,inspect
from run58 import files as older,READER as PREVIOUS

seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def sources():
    return dict(earlier=older(),teacher={k:pin(HERE/k) for k in
        ("source59.py","induct59.py","grammar59.py")})


def fit(mode):
    response = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct59.py")],
                input=b"[]",capture_output=True)
    require(response.returncode==0,response.stderr[:1300])
    study = json.loads(response.stdout)
    print("lesson",study["program"],study["terms"],study["work"],flush=True)
    seal("school59",dict(reader=PREVIOUS,study=study,inputs=sources()),mode)


if __name__=="__main__":
    fit(sys.argv[1])

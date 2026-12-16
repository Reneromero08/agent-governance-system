"""Practice banking a table and a policy before drawing any test case.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
import json

from worlds73 import school,keys,TRAIN,PRACTICE,draw
from matrix73 import Universe
from menu73 import menu,policy_input
from induce73 import learn


def stamp(obj):
    return sha256(json.dumps(obj,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def call(job,data):
    script = Path(__file__).resolve().parent/"policy73.py"
    r = subprocess.run([sys.executable,"-IB",str(script)],check=True,text=True,
                       stdout=subprocess.PIPE,input=json.dumps([job,data]))
    return json.loads(r.stdout)


def practice(old):
    result = learn(school())
    data = []
    for key in keys(TRAIN,16,PRACTICE):
        u = Universe(draw(*key,PRACTICE,old))
        if u.failed:
            rows,_ = menu(u,"learned",result["index"])
            data.append([policy_input(rows),[int(u.losses(pi,w)==0) for pi,w,*_ in rows]])
    return dict(fit=result,policy=call("fit",data),practice=stamp(data))

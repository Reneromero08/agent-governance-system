"""Send a nameless set of paid histories to an isolated interpreter.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import json
import subprocess
from blind50 import HERE,PARENT,pin,earlier,older,lineage,project_history,seal,PREV,LIMIT,HISTORY

LIMIT_PAID = 640


def sources():
    return dict(parent=older(),current={f:pin(HERE/f) for f in (
                "fit50.py","induct50.py","distances50.py","blind50.py")})


def train(mode):
    feature,learner,_,params = lineage()
    examples,bill = project_history(feature,learner,params)
    result = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct50.py")],
        input=json.dumps([examples,LIMIT,LIMIT_PAID-1]),capture_output=True,text=True)
    if result.returncode:
        raise ValueError(result.stderr)
    study = json.loads(result.stdout)
    print(study,bill,flush=True)
    if mode!="inspect":
        seal("school50",dict(study=study,source=PREV,history=HISTORY,bill=bill,files=sources()),mode)


if __name__=="__main__":
    train(sys.argv[1])

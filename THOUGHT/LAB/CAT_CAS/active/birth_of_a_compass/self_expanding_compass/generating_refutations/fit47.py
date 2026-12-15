"""Cold read the previous instruction and select an experiment in isolation.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
import subprocess

from links47 import HERE,PRIOR,instructions,pin,build,seal,LESSON


def files():
    return {f:pin(HERE/f) for f in ("links47.py","rivals47.py","course47.py","fit47.py")} | {
            f:pin(PRIOR/f) for f in ("rivals46.py","worlds46.py","link46.py")}


def fit(mode):
    base,memory,terms,ranking = instructions()
    logs,bill = build(base)
    child = subprocess.run([sys.executable,"-B","-I",str(HERE/"course47.py")],
          input=json.dumps([logs,memory,ranking,terms]),capture_output=True,text=True)
    if child.returncode:
        raise ValueError(child.stderr)
    result = json.loads(child.stdout)
    print(result["winner"],result["lessons"],len(result["trials"]),result["costs"])
    for t in result["trials"]:
        if t["plan"] in (result["winner"],[0,1,0],[0,1,1],[1,0,0]):
            print(t,flush=True)
    seal("practice47",dict(program=result,inputs=files(),bill=bill,lesson=LESSON),mode)


if __name__=="__main__":
    fit(sys.argv[1])

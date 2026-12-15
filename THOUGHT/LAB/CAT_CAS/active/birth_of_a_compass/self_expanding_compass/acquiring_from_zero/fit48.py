"""Recover the reader and send only the paid histories to a clean interpreter.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import subprocess
import sys
from transfer48 import HERE,PARENT,pin,logs,PREV,lineage,seal


def sources():
    return dict(current={f:pin(HERE/f) for f in (
        "fit48.py","buyer48.py","sensor48.py","course48.py","adversary48.py","transfer48.py")},
        inherited={f:pin(PARENT/f) for f in ("links47.py","rivals47.py","eighth47.py")},
        prior=pin(PARENT.parent/"generating_counterexamples"/"worlds46.py"))


def train(mode):
    plan,params = lineage()
    trails,paid = logs(params[0])
    result = subprocess.run([sys.executable,"-B","-I",str(HERE/"course48.py")],
        input=json.dumps([trails,*params[1:]]),capture_output=True,text=True)
    if result.returncode:
        raise ValueError(result.stderr)
    learned = json.loads(result.stdout)
    print("sensor",learned["sensor"]["atoms"],learned["sensor"]["rates"])
    print("circuit",[(x["code"],x["contacts"]) for x in learned["path"]])
    print("school",learned["lessons"],len(learned["trials"]),learned["meter"])
    print("choice",learned["message"],learned["trials"][0],flush=True)
    seal("school48",dict(lesson=learned,source=PREV,past=paid,files=sources()),mode)


if __name__=="__main__":
    train(sys.argv[1])

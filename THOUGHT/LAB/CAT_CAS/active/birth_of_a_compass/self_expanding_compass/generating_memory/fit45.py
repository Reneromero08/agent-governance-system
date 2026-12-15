"""Generate a policy on past paid failures. No new schedule is opened here.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import subprocess
import sys
from link45 import build, seal, pin, HERE, ANCESTOR


def sources():
    return {name:pin(HERE/name) for name in ("fit45.py","memory45.py","link45.py","seventh45.py")}


def fit(mode):
    from seventh45 import lineage, save
    base = lineage()
    xs,bill = build(base)
    child = subprocess.run([sys.executable,"-I","-B",str(HERE/"memory45.py")],
        input=json.dumps(xs),text=True,stdout=subprocess.PIPE,check=True)
    log = json.loads(child.stdout)
    writer = save(log["code"],base)
    print("generation",log["code"],len(log["trials"]),writer["ranks"],writer["changed"],flush=True)
    ref = seal("search45",dict(fit=log,paid=bill),mode)
    seal("reader45",dict(inputs=sources(),parent=ANCESTOR,writer=writer,log=ref),mode)


if __name__=="__main__":
    fit(sys.argv[1])

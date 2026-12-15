"""Open only historical paid traces. Transfer the selected ranking in its own packet.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
import subprocess
from link46 import lineage, build, ROOT, OLD, pin, seal, ACTION


def sources():
    return {p.name:pin(p) for p in [ROOT/f for f in ("link46.py","rivals46.py","worlds46.py","fit46.py")]+
            [OLD/f for f in ("memory45.py","fork45.py","synthesize45.py","link45.py")]}


def fit(mode):
    base,memory,_ = lineage()
    logs,paid = build(base)
    job = subprocess.run([sys.executable,"-I","-B",str(ROOT/"worlds46.py")],
                         input=json.dumps([logs,memory]),capture_output=True,text=True)
    if job.returncode:
        raise ValueError(job.stderr)
    obj = json.loads(job.stdout)
    print("winner",obj["winner"],"practice",obj["practice"],obj["parents"],obj["work"])
    for r in obj["trials"]:
        if r["program"] in (obj["winner"],obj["practice"],["none",0],["hard",0]):
            print(r)
    seal("lesson46",dict(lesson=obj,source=ACTION,files=sources(),historical_bill=paid),mode)


if __name__=="__main__":
    fit(sys.argv[1])

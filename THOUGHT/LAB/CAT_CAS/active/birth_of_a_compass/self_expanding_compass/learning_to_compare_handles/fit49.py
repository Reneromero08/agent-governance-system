"""The teacher receives signed observations and anonymous comparisons only.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import subprocess
import sys
import json
from bridge49 import HERE,PARENT,pin,practice,lineage,seal,PREV
from fit48 import sources as earlier


def sources():
    return dict(previous=earlier(),bridge=pin(PARENT/"ninth48.py"),
                direct={f:pin(HERE/f) for f in ("fit49.py","apprentice49.py",
                    "bridge49.py","contrast49.py")})


def train(mode):
    (atoms,_),_,params = lineage()
    base,memory,terms,ranking = params
    streams,costs = practice(atoms,base)
    result = subprocess.run([sys.executable,"-I","-B",str(HERE/"apprentice49.py")],
        input=json.dumps([streams,memory,ranking]),capture_output=True,text=True)
    if result.returncode:
        raise ValueError(result.stderr)
    report = json.loads(result.stdout)
    print(report,costs,flush=True)
    if mode!="inspect":
        seal("school49",dict(study=report,source=PREV,costs=costs,files=sources()),mode)


if __name__=="__main__":
    train(sys.argv[1])

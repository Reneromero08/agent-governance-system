"""Cold restart from the two prior object edits through fresh transfer and exact scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from hashlib import sha256
import subprocess
import sys

from revisit import ROOT,STUDENT,replay

PLANS = "47bada0839c65f75d879336cee43d153d0a9c803d867b88af0332bbc399990b2"
SCORE = "196911e57c510a723344c73e2d49299e96c6608871225e3e10b7f6709a7b3d6f"


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in (("plans.holo",PLANS),("scores.json",SCORE)):
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Wrong "+name)
    replay()
    for script,pin in (("predict_new.py",STUDENT),("external.py",PLANS)):
        subprocess.run([sys.executable,"-B","-s","-u",script,"check",pin],cwd=ROOT,check=True)

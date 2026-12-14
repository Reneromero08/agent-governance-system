"""Reproduce selection, post-selection comparisons and the inherited pointer in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDENT = "75ac1e604941b912ac8d896c9283b02a9a22937c3e386f1c36dce3851090ebe0"
PINS = {"committee.holo":"fc223e496fb167f9cbc7cc1225cd1e446069e28e64ef1bc5fb3b9c38f065fada",
        "coverage.json":"afa6d69a5b9c4a79697a6e6df567d00c87a33a2e84bd0fef0befdd6594d4c15e","student.holo":STUDENT}


def replay():
    for file,pin in PINS.items():
        if sha256((ROOT/file).read_bytes()).hexdigest()!=pin:
            raise ValueError("Evidence mismatch "+file)
    for script in ("committee.py","coverage.py","student.py"):
        subprocess.run([sys.executable,"-B","-s","-u",script,"check"],cwd=ROOT,check=True)


if __name__=="__main__":
    replay()

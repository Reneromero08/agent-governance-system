"""Repeat the experiment and proof with clean process state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding
"""
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for filename in ("one_sign.py","measure.py","verify.py"):
        subprocess.run([sys.executable,"-B","-s","-u",filename,"check"],
                       cwd=Path(__file__).resolve().parent,check=True)

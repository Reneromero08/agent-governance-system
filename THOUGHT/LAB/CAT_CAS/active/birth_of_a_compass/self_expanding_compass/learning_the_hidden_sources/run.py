"""Rebuild the learner, replay each cold cohort and verify the two receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from pathlib import Path
import subprocess
import sys


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    root = Path(__file__).resolve().parent
    for command in (["buy.py","check"],["remember.py","check"],
                    ["collect_sessions.py","check","0"],["collect_sessions.py","check","1"],
                    ["certify.py"]):
        subprocess.run([sys.executable,"-B","-s","-u",*command],cwd=root,check=True)
    print("Reproduced source inference, model installation, paid trials and verification.")

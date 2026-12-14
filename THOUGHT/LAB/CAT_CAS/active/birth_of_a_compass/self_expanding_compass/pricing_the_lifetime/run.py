"""Recover weights, reconstruct both cohorts and verify the full price study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for args in (["lifetime.py","check"],["market.py","first","check"],["market.py","second","check"],
                 ["verify_payoff.py","check"]):
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=Path(__file__).resolve().parent,check=True)

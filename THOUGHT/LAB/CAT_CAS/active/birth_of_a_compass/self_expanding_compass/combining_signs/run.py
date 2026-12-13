"""Replay the refused update and verify its exact receipt.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PIN = "17ee51a32aff69bdb5fb98ca2cd3da461992b7cc72e6863007351319de88b34a"

if __name__=="__main__":
    if sys.argv[1:]!=["check"] or sha256((ROOT/"operations.holo").read_bytes()).hexdigest()!=PIN:
        raise ValueError("Use check with the pinned receipt")
    for cmd in [["test_signs.py"],["choose_signs.py","learn","check"]]:
        subprocess.run([sys.executable,"-B","-s","-u",*cmd],cwd=ROOT,check=True)

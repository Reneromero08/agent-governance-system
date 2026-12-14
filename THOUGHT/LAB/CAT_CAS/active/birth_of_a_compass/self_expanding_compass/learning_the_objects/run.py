"""Reproduce every weight edit, held-out proposal and independent check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from hashlib import sha256
import subprocess
import sys

from replay import ROOT,replay

SCORE = "b92c0998431f8c7695703fc259dfa984de65336be2fec0b85b73b041b178816b"


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    if sha256((ROOT/"scores.json").read_bytes()).hexdigest()!=SCORE:
        raise ValueError("Changed scores")
    replay()
    subprocess.run([sys.executable,"-B","-s","-u","score.py","check"],cwd=ROOT,check=True)

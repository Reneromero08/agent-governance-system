"""Rebuild phase memory from earlier measurements and reproduce the fresh transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "family.holo":"7a14bfca4a3d99b16923bc759079413a0691d7ab07529adf09f18eb7696a3568",
    "plans.holo":"d609f4b5b37fa7099840aa165282e9add2a42553dc7c92bf514633344086dd9b",
    "scores.json":"7578ce7b8713371211980d5a8e1c9fd109f4af35620918d29e677f612c89b58d",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_remembered.py"],["build_challenge.py","check"],
                 ["execute_recall.py","plan","check",PINS["family.holo"]],
                 ["execute_recall.py","audit","check",PINS["plans.holo"]],
                 ["missed_challenges.py","check"],["rotation_check.py","check"]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

"""Reconstruct the weights and both stages of held-out transfer in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "learning.holo":"20810288f167bd2cdb8392f1699559f93cbab5b0dfc47477d5bf0c1c6bd90b00",
    "testing.holo":"ac4430ebd145f3360333616ce76700a0f37f66caabcec1e52abedf04b82f0ba9",
    "assessment.json":"14d4c0c6d26ad0f3b49423d0f2843ab3c7d8b43b56f4ab55257f08483de0ae2a",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_value.py"],["study_value.py","fit","check"],
                 ["study_value.py","plan","check",PINS["learning.holo"]],
                 ["study_value.py","assess","check",PINS["testing.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

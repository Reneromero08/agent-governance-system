"""Reproduce the real promotion, retained program, challenge plans and all cold checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "growth1.holo":"2b82206714284d9a773d96e9a6492da1e378fac75476cafac18e9476ec049c89",
    "rejection2.json":"59af6007b9a726a5764b61f5690ab217e20a8c3f18ba65333d77db68926259c9",
    "trees.holo":"b4d61686115fff15e069d7acae215848ebd905e4f3aa1a5812e0b6ae6aa10caa",
    "cold.json":"7a84dd58b29a59a191676a002e004c88ad07a8f3443fb05b9e0a3fcbf51270c3",
    "scores.json":"482b30d2507ce944d765d6480985ffcf63a75cd18affa2533bda9ff24e73eaa5",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in FILES.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    tree,cold = FILES["trees.holo"],FILES["cold.json"]
    # This replays the successful first transition directly. Each call
    # to one_update independently reproduces the second no-op as well.
    for args in [["test_growth.py"],["expand_rules.py","step","check","1","34cb91b9f1479bdf33974612cd9830b73b5a11e0ae2c0ff16c964a1f2e9b2422"],
                 ["one_update.py","plans","check"],["one_update.py","deploy","check",tree],
                 ["one_update.py","audit","check",tree,cold]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

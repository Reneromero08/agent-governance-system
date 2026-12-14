"""Rebuild the trained and deployed controls, including every rejected trial, in fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from pathlib import Path
import subprocess
import sys

TRAINED = "978b4bd2e5e349cdca8f2588c7d585af38e43a633572512f9c0455e7c73d9214"
READER = "568f8aa7e95e3cf84bdda9d8134c49782190eae5f28c51b90c907bfe8ba778fe"
TRIALS = ["c9fe9c9c15230fb09bedc19aee2a489c2323381a6ae8ece56f5f06004ec2986f",
          "24feef6e62e195ed20f8dd852ec9f5e2b3367c5ddebab0ff6f8c86043e5f2f6a"]


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    commands = (["train.py","check"],["carry_revision.py","check",TRAINED],
                ["cold_transfer.py","check",READER,"first"],["cold_transfer.py","check",READER,"second"],
                ["verify_revision.py"])
    for cmd in commands:
        subprocess.run([sys.executable,"-B","-s","-u",*cmd],cwd=Path(__file__).resolve().parent,check=True)
    print("Verified every schedule, gate, replay, receipt and training choice.")

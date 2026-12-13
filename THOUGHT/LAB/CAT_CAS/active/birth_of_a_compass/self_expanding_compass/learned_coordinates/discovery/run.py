"""Replay autonomous discovery, admission, cold transfer and the paired evidence without edits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from pathlib import Path
import subprocess
import sys


def main():
    if sys.argv[1:] != ["check"]:
        raise SystemExit("Use python -B run.py check")
    directory = Path(__file__).resolve().parent
    for name in ("learn", "admit", "transfer", "experiment", "evaluate", "revisit", "chain"):
        print("Replaying", name, flush=True)
        subprocess.run([sys.executable, "-B", "-s", name+".py", "check"], cwd=directory, check=True)
    subprocess.run([sys.executable, "-B", "-s", "-m", "unittest", "-v", "test_discovery"],
                   cwd=directory, check=True)


if __name__ == "__main__":
    main()

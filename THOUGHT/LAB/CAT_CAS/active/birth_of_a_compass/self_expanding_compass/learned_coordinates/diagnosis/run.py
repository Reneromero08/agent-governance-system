"""Replay the frozen experiment from practice to final judgments, without issuing new evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from pathlib import Path
import subprocess
import sys


def main():
    home = Path(__file__).resolve().parent
    if sys.argv[1:] != ["check"]:
        raise SystemExit("Use python -B run.py check")
    for script in ("diagnostic", "predict", "propose", "commission", "score", "proof", "bind"):
        print("Replaying", script, flush=True)
        subprocess.run([sys.executable, "-B", "-s", script+".py", "check"], check=True, cwd=home)
    subprocess.run([sys.executable, "-B", "-s", "-m", "unittest", "-v", "test_diagnosis"],
                   check=True, cwd=home)


if __name__ == "__main__":
    main()

"""Train, freeze decisions, verify real measurements, and replay all comparison arms.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import sys
import subprocess

from labio import ROOT, check


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    if sys.argv[1] == "check":
        subprocess.run([sys.executable, "-B", "fit.py", "check"], cwd=ROOT, check=True)
    from trial import run
    run(sys.argv[1] == "record")
    if sys.argv[1] == "check":
        subprocess.run([sys.executable, "-B", "-m", "unittest", "test_coordinates"],
                       cwd=ROOT, check=True)

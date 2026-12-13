"""Reproduce development, sealed transfer and the separate retrospective input bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "refit.holo":"68c5fff28ea90e147572405ac06e96973addd453d699cc732f393d205d13ec01",
    "picks.holo":"f97303d83d3bc5f46cc7f3423d32001988fa44089b0fba28dca92f2f54192fb1",
    "plans.holo":"ccf534d0b7a5760f8c537bec6be00f668110786917515a21b4b0ad8a5e5cedc5",
    "scores.json":"7deb34e526934218ef83ae8d9ecf8f1ff9c918f0b59de9757747d14c753bf87e",
    "support.json":"ef6504cf13d1b7ade148d917e5ab5ec2fdfc384fd5152c3547eeefdaf2b17e60",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for cmd in [["native_revision.py","train","check"],
                ["native_revision.py","bind","check",PINS["refit.holo"]],
                ["audit_revision.py","measure","check",PINS["picks.holo"]],
                ["audit_revision.py","audit","check",PINS["plans.holo"]],
                ["support_audit.py","check"],["check_support.py"]]:
        subprocess.run([sys.executable,"-B","-s","-u",*cmd],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

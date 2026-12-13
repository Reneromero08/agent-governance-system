"""Reproduce the joint obstruction, fit, decisions, cold deployments and independent checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "route.holo":"4f370cef0acbbf300ccdc2e7cef4398944d37990aee4f327161ad59039036075",
    "trees.holo":"dd729f589458fd2ae69eb232c8e832c9a936e175d4ab9ecb01c3438fd4a2d5f8",
    "cold.json":"e983abeb21f3f8c149477605fa072f759bf87b498647ccda267a959c7746c60b",
    "scores.json":"c16b33da31d498ce388765fc3a19f6ad00f4ba292f1859fdc3b90ae2dedfc34e",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in FILES.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    policy,tree,cold = FILES["route.holo"],FILES["trees.holo"],FILES["cold.json"]
    for args in [["test_route.py"],["routing.py","check"],
                 ["use_route.py","plans","check",policy],
                 ["use_route.py","deploy","check",tree],
                 ["use_route.py","audit","check",tree,cold]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

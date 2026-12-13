"""Reconstruct the ranking, sealed challenges, tape trials and independent bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "strategy.holo":"2e57e7dd74fb5de924d0b0f7c519d523384d3e983489505621c8a7919f990c77",
    "choices.holo":"1bbcc0a28f24eb517705f68b6d4f392eb38c0afe67305ce5e40263b445480149",
    "results.json":"eb622cb2381a4879c6cffef56515eadb51ee16f025752075e17a4fe2359812cb",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in FILES.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for args in [["test_challenge.py"],["probe_trial.py","train","check"],
                 ["probe_trial.py","schedule","check",FILES["strategy.holo"]],
                 ["probe_trial.py","assess","check",FILES["choices.holo"]],
                 ["ceiling.py","check"]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

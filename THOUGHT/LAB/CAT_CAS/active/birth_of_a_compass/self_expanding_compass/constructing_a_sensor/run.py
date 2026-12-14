"""Replay the discovery, native writes, sensor transfer, empirical audit and exact comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "programs.holo":"a348fdb837ef67e865cfd9089e0641ee6e9d6c76035c40980eec3490060115b0",
    "sensors.holo":"3d05027934d5de80b7020fc900cf5e6b6c775d3956560d729778ac1f7c68b558",
    "scores.json":"a79f6da5bd963219000b871a4061fd874b0fe469b0fceadc71eea4947a691465",
}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    lab = [sys.executable,"-B","-s","-u"]
    system = ["python3","-B","-u"]
    for args in (lab+["micro.py"],lab+["construct.py","check"],system+["score.py","check"],
                 system+["filter_basis.py"]):
        subprocess.run(args,cwd=ROOT,check=True)
    print("Reproduced the weights, the measurement families and the checks.")

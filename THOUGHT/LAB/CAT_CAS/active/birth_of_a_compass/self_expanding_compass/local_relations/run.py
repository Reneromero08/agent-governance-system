"""Reproduce the frozen inference, proof checks, scoring and diagnostic in fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "predictions.holo":"ad6858bb2daa5c57423f8445e51412040ee99eecd092b668db9821a4b18a394f",
    "proof.json":"c2172d7c480c0cb8068ca81a60594c48e092f2fc1271faaf8b28dc520293ac17",
    "scores.json":"993cc261c472524f6e71cb465c5e3b1b776dd956ec3d84a25925f55be17545f6",
}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    lab = [sys.executable,"-B","-s","-u"]
    stim = ["python3","-B","-u"]
    for cmd in (lab+["micro.py"],lab+["construct.py","check"],
                lab+["verify_statements.py","check"],stim+["score_hidden.py","check"],
                stim+["collision.py"]):
        subprocess.run(cmd,cwd=ROOT,check=True)
    print("Reproduced all three sealed records and the alignment failure.")

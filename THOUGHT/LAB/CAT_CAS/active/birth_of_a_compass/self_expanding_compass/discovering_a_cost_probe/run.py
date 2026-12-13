"""Replay the development, native model, proposals, conditional release, measurement and bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo": "3b418e96f7cc32126c9d3ff268974fd22d357435e8532bb2a61bc159b305b512",
    "probes.holo": "45f541455bbec30c9fa097b97af6fc468e8c7ca44cd065c45e381734990d6884",
    "choices.holo": "30f6db7be4161bb1f79f700295e86bdee0eaf70137c7ccad1fa242c3d9b1f97e",
    "scores.json": "37490aaa00f9be4b02d579276c7e4a4da9992813a954ae13c63242397505b505",
    "width.json": "b9f91c758782adcad024a8d2957bd51d8281b0c7c24a94ce58d1807ca0b17ae6",
    "origin.json": "f455ce6758f6e43512fb5ab1d88fe3cca9d928a4b2a9d52a7b8ea83c9da2d59c"
}


def verify():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Evidence drift "+name)
    for argv in [["test_sensing.py"],["probe_memory.py","check"],
                 ["bind_probes.py","probes","check",PINS["model.holo"]],
                 ["bind_probes.py","choices","check",PINS["probes.holo"]],
                 ["score_probes.py","check",PINS["choices.holo"]],
                 ["width_audit.py","check",PINS["scores.json"]],
                 ["origin_check.py","check",PINS["scores.json"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    verify()

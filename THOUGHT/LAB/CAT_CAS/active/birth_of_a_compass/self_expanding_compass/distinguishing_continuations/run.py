"""Replay from the preceding weights through independent deployment in separate interpreters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo": "3f50868d25ec93cd897e16eab46f6ad537afa94982a5262351eb2a2c968bd926",
    "trees.holo": "e3dfc48ff67717e452a7d99e7364c796a2bd6a6a23d939b489826b9694157e35",
    "actions.holo": "603552864f8f5d081fdb547fd63193cda5677f8e69ea4e00a06f441d96f76a89",
    "scores.json": "30c4c75bde74906957b9a81d767a4ac1a20bc0f9d7bf674913a42368b397b579"
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_replies.py"],["tree_memory.py","check"],
                 ["tree_bind.py","trees","check",PINS["model.holo"]],
                 ["tree_bind.py","moves","check",PINS["trees.holo"]],
                 ["measure_replies.py","check",PINS["actions.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

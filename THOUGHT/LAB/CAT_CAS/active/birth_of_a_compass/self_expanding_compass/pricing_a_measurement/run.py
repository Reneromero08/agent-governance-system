"""Rebuild the complete cost experiment in fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PIN = "b06ddae1927210c62d96dfeeb7e35ab20f50046234f6cc5b7372a1b00d32ab00"
FILES = {"forecast.holo":"3320896f454fc4c7ec7dcbe4fd6b4aa9839b7f08d2a99ddce105e3398b55101c",
         "proposals.holo":PIN,
         "scores.json":"928c39f3c85146568e155de127d5bbad88c30a6c2e99c09d07580c536491f229"}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in FILES.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for cmd in (["native.py","check"],["transfer.py","check"],["score.py","check",PIN],
                ["fallback.py"]):
        subprocess.run([sys.executable,"-B","-s","-u"]+cmd,cwd=ROOT,check=True)
    print("Reproduced all prices, choices, masks, refusals and scores.")

"""Verify pinned artifacts and reconstruct both requests and their scores in cold processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo": "fe6f52de62ce1649214af662e979144cb1bda2d2552ed0dc8428bcb236415767",
    "first.holo": "3aa691396478ed8f5042218a4bdd22d97d5c1fb217b4228ae0f51c60494aecce",
    "later.holo": "efa6975065b7bf49e273ee81d0f27083c585ad0fc72e11d2f632f22cf178ac1a",
    "scores.json": "d8086b389ba763f14e9909fa175bc720bd8f4eedbf8d62ae27a810147a8b6afd"
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_decisions.py"],["decision_memory.py","check"],
                 ["issue_requests.py","first","check",PINS["model.holo"]],
                 ["issue_requests.py","later","check",PINS["first.holo"]],
                 ["measure_decisions.py","check",PINS["later.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

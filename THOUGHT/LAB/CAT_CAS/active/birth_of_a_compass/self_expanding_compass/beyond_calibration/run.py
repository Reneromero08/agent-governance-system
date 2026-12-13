"""Replay from the earlier reader and check every new commitment and measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo":"3c2dfe95bd6f239e66b5777391c76c11300ec04ba77833d6c5775f687a8ed1ab",
    "questions.holo":"8cfb42a86e041844ccfacbabcd023e8f8e1db4f16f987a9cb1207a24f56b9cfd",
    "actions.holo":"5eb179f7a0b6b213e5114cb18ead930ddc5d15f4f94dc4f3f38896d129a6730b",
    "scores.json":"4ada0b08d097dad9b306802a556f6d3ac9b0a5868b49f9ad93e0dfa92297e10f",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_bank.py"],["bank_memory.py","train","check"],
                 ["bank_memory.py","bind","check",PINS["model.holo"]],
                 ["before_continuation.py","check",PINS["questions.holo"]],
                 ["score_continuation.py","check",PINS["actions.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

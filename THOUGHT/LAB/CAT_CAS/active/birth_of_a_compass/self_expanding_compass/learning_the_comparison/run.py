"""Cold replay from the sealed predecessor through acquisition, weight fitting and all releases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo":"45e708cc8dcd8daeec81b74ef697b1cd9041d3bf998fdc4a44cd7af4aa040fc3",
    "questions.holo":"d908275d164b09cf6c9a072a364d34b4442d0f269e58a8329480640511a5a824",
    "actions.holo":"dcec1a93f3a302e802a571cebbd58c386c6f59c5ffaaf7ba6a61dec0b67d786f",
    "scores.json":"c6cd5364c12c5ecb0b43ca0215ccab77f48cfc2355b0eb79913693feb07d6788",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_comparison.py"],["comparison_memory.py","train","check"],
                 ["comparison_memory.py","bind","check",PINS["model.holo"]],
                 ["comparison_actions.py","check",PINS["questions.holo"]],
                 ["measure_comparison.py","check",PINS["actions.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

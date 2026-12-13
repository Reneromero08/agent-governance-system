"""Cold reconstruction of every registered policy, reply and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo":"2f7c78cc1b7f824394b3227c97862962b6f090b5966285d0438a47a8d8d3d0e1",
    "questions.holo":"59f338faa39c055a8b599a644ed990a64c91ee2a874195afc7b1e12a7388be7b",
    "responses.holo":"3577e505410235ab95230dab15e0a9bcd61092081e8963fa86d29b1369c46f50",
    "actions.holo":"d1ca3a5f74dc21adbcb35568594ed1ac55e0bb9333ecb5063a7849d32d4f1c46",
    "scores.json":"7217d0756128b242617410075463a048a7eb3f25389c502930bde0bda2dc5209",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_menu.py"],["memory_menu.py","train","check"],
                 ["memory_menu.py","bind","check",PINS["model.holo"]],
                 ["conditional_menu.py","condition","check",PINS["questions.holo"]],
                 ["conditional_menu.py","transfer","check",PINS["responses.holo"]],
                 ["measure_menu.py","check",PINS["actions.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

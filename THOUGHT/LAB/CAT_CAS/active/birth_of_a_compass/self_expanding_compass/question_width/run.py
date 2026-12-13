"""Cold reconstruction of the width controller and every conditional decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "model.holo":"a058b9db57d2323734dfffc8266cd488522e2e85b970594098d2aebca18fed45",
    "questions.holo":"45b0eda560c459c5fd09ce8115252f66fb81c21296f185547aa1228439945756",
    "responses.holo":"fc0be166024a83a7de87971cca0dc1b7d14b3751a561d72e42b63921144ae61c",
    "actions.holo":"77b4666a6facd8a6c95672a6a1c42cda020ea943b9675bc8d2833a149937dfdc",
    "scores.json":"9f6f9a9d60afc4da72d67c5b47f6728a56f8f0d982e86be267f467a8dd6d5dfe",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_width.py"],["width_memory.py","train","check"],
                 ["width_memory.py","bind","check",PINS["model.holo"]],
                 ["port_reader.py","condition","check",PINS["questions.holo"]],
                 ["port_reader.py","transfer","check",PINS["responses.holo"]],
                 ["measure_width.py","check",PINS["actions.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

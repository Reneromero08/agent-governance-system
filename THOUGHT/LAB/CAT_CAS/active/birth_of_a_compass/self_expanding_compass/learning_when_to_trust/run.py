"""Rebuild from Reader 39, then verify all live decisions in a new interpreter.

FRAME: calibration
CONSTRUCTION INPUTS: earlier sealed programs and deterministic practice
VERIFICATION INPUTS: byte pins, direct register checks, Lean and paid behavior of both readers
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
PINS = {
    "select41.holo":"51e69dbfb5a55eb4979180cd8d8ae8f9f1b04fcdd5c3bf6b2648d273fc1cb77f",
    "guard41.holo":"ee3b0dd1c1910192a650b1bd16df5497614f4179fcfdd4f67402394ab8f635c3",
    "audit40.holo":"276497e63b00720bd1ad9a426021dcdbceb8de5b6b35b055aa2fc755c0adb48a",
    "calibration40.holo":"aa82c25a7cace52bf70bd92e191e01ef6e37412e5d40080b77b6b70a29306bfe",
    "fit40.holo":"a1f647c37fbbaadbf2dff4e68afe5e81c5ad4206690d5a8da417dabba1476f91",
    "lag41.holo":"b49084599c554d0b53c6c249e928af791f815259df89e9ec11b3c1ec0e759730",
    "proof40.holo":"ead063aa13d1c34985e078f77576bed6fbafd376da8eaf2a313b764eacd849c7",
    "reader40.holo":"f03a4e701a69615ada8c29a35e246c6ad9450fe092b30a6618a9ea88e6150532",
    "reader41.holo":"4e363a8326013757844cc1c213ffd70f4ae85665206ab8fc380d05e89ce2a4b3",
    "switch40.holo":"07fadf39bdeae090699f31f20ccef3790cab516dd3ab388339085692888967cd",
    "transfer40.holo":"975749c74625bdaae6cfb333ce72711f7fb88b4f29d0550be7b177e37c21b27f",
}


def first():
    import discover40
    from grade40 import grade,cold
    from transfer40 import transfer
    from calibrate40 import calibrate
    from guard41 import train
    discover40.discover("check")
    data = cold()
    grade("check",data)
    transfer("check",data)
    calibrate(data,"check")
    train("check",data)


def second():
    from grade40 import cold
    from audit40 import check
    from proof40 import proof
    from test41 import test
    from select41 import evaluate
    data = cold()
    check("check",data)
    proof("check",data)
    test("check",data)
    evaluate("check",data)


def run():
    before = perf_counter()
    subprocess.run([sys.executable,"-B","-u","run.py","rebuild"],cwd=ROOT,check=True)
    print("rebuild seconds",round(perf_counter()-before,3),flush=True)
    second()
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("packet changed "+name)
    print("Readers 40 and 41 replay OK",len(PINS),"receipts",round(perf_counter()-before,3),"s")


if __name__=="__main__":
    if sys.flags.optimize or sys.argv[1:] not in (["check"],["rebuild"]):
        raise SystemExit("Use python -B run.py check")
    if sys.argv[1]=="rebuild":
        first()
    else:
        run()

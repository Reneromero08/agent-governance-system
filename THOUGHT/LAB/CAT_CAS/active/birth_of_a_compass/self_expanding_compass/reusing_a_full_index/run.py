"""Check the entire frozen memory experiment from the previous reader in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PINS = {
    "policy.holo":"2a41419b2b64d798f67702a34f070d65320de0776281b2df3dbcb0daaaa177ec",
    "frozen0.holo":"3d25241e92747481ec6d6973eb321c81a53982100e967ba592252e393c870c03",
    "frozen1.holo":"6831f31c76d96b5c1fdfba54c033deaae09d6ea0aadf5c4d3e10a5163bd3d99f",
    "scores.json":"32f9972bf5beb60166ab90763a3856fc3ede513b22c4477bdd11671a8914fcb2",
}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for cmd in (["store_schedule.py","check"],["evaluate_policy.py","check","0"],
                ["evaluate_policy.py","check","1"],["certify.py"]):
        subprocess.run([sys.executable,"-B","-s","-u"]+cmd,cwd=HERE,check=True)
    print("Reproduced the schedule, two cold transfers, independent minima and paired receipts.")

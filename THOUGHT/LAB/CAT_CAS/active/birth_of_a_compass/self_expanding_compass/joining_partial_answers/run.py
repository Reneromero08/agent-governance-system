"""Reproduce the weight edit, both cold transfers, the independent audit and corruption tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIRST = "4f9e1146db4404f9c8a075ecee78ac7ed400bb833e29214846d1f85a34193a61"
SECOND = "90298268a9e449d3c64835ecbbf12fc2c9026096cbdfe2b7515a089f8e17776a"
FILES = {"operators.holo":"44994cb8e616b117cc1e3f45bde01b68e13d715ca72533f3a2009f53a994b5c2",
         "cohort0.holo":FIRST,"cohort1.holo":SECOND,
         "scores.json":"5f99563561637711a0af0d70befe7c7548166218603d5216da4477f718807708"}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in FILES.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for cmd in (["write_search.py","check"],["challenge.py","check","0"],
                ["challenge.py","check","1"],["compare.py","check",FIRST,SECOND],
                ["audit_checks.py"]):
        subprocess.run([sys.executable,"-B","-s","-u"]+cmd,cwd=ROOT,check=True)
    print("Reproduced the update, proposals, training witness and independent audit.")

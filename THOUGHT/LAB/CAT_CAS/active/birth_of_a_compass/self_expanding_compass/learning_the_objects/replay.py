"""Recover the languages and observations in three separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIRST = "a8bd37b6d14f01741eff1760750a2dad604e9b03d333e167f971082c71231f34"
SECOND = "43359dbe0160220cc7cbb247df83e428a2b4c772d8c62a9fe5060c7343d55d19"
OFFERS = "98eb4fff4a1cfbf6900f4e7e610ff7de324adf04a61633ee8603867476674e59"


def replay():
    for name,pin in (("pairs.holo",FIRST),("occurrences.holo",SECOND),("offers.holo",OFFERS)):
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Unexpected packet "+name)
    for args in (["access.py","check","0"],["access.py","check","1",FIRST],
                 ["exercise.py","check",SECOND,FIRST]):
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    replay()

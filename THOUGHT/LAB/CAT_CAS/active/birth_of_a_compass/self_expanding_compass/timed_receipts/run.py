"""Verify all frozen observations, timings and the follow-up in fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCHEDULE = "0ee6fac961b7f69ca61a615d850313d585898da5b6489b79cc560b7b14c9bca4"
SCORES = "0f480dda414fcf7139fa9f19dc661d96f993cc63c1714d196e00e971d4ed2064"
REVISED = "b8d832ccfcea5f664b49914e3fb667914d0a70e7d251023698ea84748448ac58"
CAPACITY = "cc83fd85e6d2f381c83a3c3ce3fed59554cca90b039f9d0fd77edb0450337325"
CONTRASTS = "6ca2d41364bd3c7731b461dfd58b56d160674e3cf28623bd50d42001a7c7408e"


def verify():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in [("schedules.holo",SCHEDULE),("scores.json",SCORES),
                     ("revised.holo",REVISED),("capacity.json",CAPACITY),
                     ("contrasts.json",CONTRASTS)]:
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Evidence drift "+name)
    for args in [["choose_time.py"],["check_time.py",SCHEDULE],["required_bits.py",SCHEDULE],
                 ["check_capacity.py",REVISED,SCORES],["explain_bits.py",REVISED]]:
        script,*pins = args
        subprocess.run([sys.executable,"-B","-s","-u",script,"check",*pins],cwd=ROOT,check=True)


if __name__=="__main__":
    verify()

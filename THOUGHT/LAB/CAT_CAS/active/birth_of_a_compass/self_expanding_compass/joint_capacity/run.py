"""Replay both native edits, frozen schedules, independent verification and admission.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIRST = "2e6f698307ae8a1fb7ef8dc73c9ef81bc14b8ba8bbe620ec95f842b569b16ee8"
FINAL = "c88197d7d4a411a1b18dc8cffc4c7f04fb87c28b42b96e7e97da4ccb80227e5d"
PLANS = "eb83267ba821d03575981129a340326effe28f6107f7c78c986691e45c52b961"
SCORES = "59f7f10522b8b073cb3dbdef24978b9d178840669e59387dd4930e79b274acad"


def verify():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in (("initial.holo",FIRST),("recursive.holo",FINAL),
                     ("plans.holo",PLANS),("scores.json",SCORES)):
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Evidence drift "+name)
    for args in [["policy_memory.py","0","check"],["policy_memory.py","1","check",FIRST],
                 ["bind_programs.py","check",FINAL],["verify_transfer.py","check",PLANS]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    verify()

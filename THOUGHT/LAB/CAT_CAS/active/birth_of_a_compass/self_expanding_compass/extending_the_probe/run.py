"""Rebuild both edits, observation trees, commitments and independent evaluations in fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "first.holo": "e3df3d622605c6b99604e33477369e1f7fd2bc09d8a0fc37ce549da892843cf1",
    "next.holo": "3df184eb3b758e958b06164a95e6788f6e7aeb9d68e7697a410b7cacc4ade9f1",
    "probes.holo": "43f320de58f30a430677ee2df839cca9f16ff1218371d13e25872004bd3fb30e",
    "choices.holo": "2771688a5c6b713510e4464344e1e1ce201880f2b015b9a8b9abc6f14f0190be",
    "scores.json": "b3c8c4cb39205767174f6a351d8f4f85eeb4cea4faa66847e845441126e50deb",
    "economy.json": "d420a0d0cb5c983ae90e9d40946f51d75c799d999477f2317490fabdb4ae5a25"
}


def verify():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Evidence drift "+name)
    for args in [["edit_memory.py","first","check"],
                 ["edit_memory.py","next","check",PINS["first.holo"]],
                 ["bind_extension.py","probes","check",PINS["next.holo"]],
                 ["bind_extension.py","choices","check",PINS["probes.holo"]],
                 ["score_extension.py","check",PINS["choices.holo"]],
                 ["charge.py","check",PINS["scores.json"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=ROOT,check=True)


if __name__=="__main__":
    verify()

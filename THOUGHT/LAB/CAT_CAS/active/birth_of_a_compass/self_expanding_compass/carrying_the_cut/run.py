"""Rebuild the carrier and compare the charts in separate cold processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
import subprocess
import sys

from wiring import ROOT,pinned

EVIDENCE = {"families.holo":"01a5df40310b266d0e5901d0306c04d24eaf52ab1ed46e63bbcf2530c54bcac2",
            "audit.json":"c8251ef0390b70efd45900062123dc6be1fc30dbc44e8c63ba3008ab61eb647c"}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in EVIDENCE.items():
        pinned(ROOT/name,pin)
    for script in ("carry.py","audit.py"):
        subprocess.run([sys.executable,"-B","-s","-u",script,"check"],cwd=ROOT,check=True)

"""Reproduce public transfer, including all recorded sensitivity cases and negative controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
import subprocess
import sys
import unittest

from transfer_base import HERE, check, digest
import test_sender

SEAL = "12a36c87053c2375375d91335d996e4457a44c00441412039814f95f4a91501c"
SCORES = "816c14df60739aba06ae5dc144faaad0d9fd3673e772ac90b0c40f0e806b28e9"


def run():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for name,h in [("senders.holo",SEAL),("scores.json",SCORES)]:
        check(digest((HERE/name).read_bytes())==h, "Changed "+name)
    for name,pins in [("encode_sender",[]),("use_sender",[SEAL])]:
        subprocess.run([sys.executable, "-B","-s","-u", name+".py","check",*pins],
                       cwd=HERE,check=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_sender)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Controls failed")


if __name__=="__main__":
    run()

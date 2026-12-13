"""Replay feedback, restricted affine families, the cold sender and retained histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
import subprocess
import sys
import unittest

from share_base import PLACE, check, digest
import test_shared

POLICY = "34cb91b9f1479bdf33974612cd9830b73b5a11e0ae2c0ff16c964a1f2e9b2422"
FAMILY = "4e22ac8a6a0fcc7179849b73a763be90b6c206871e39749628b68b247cce1abc"
TOOLS = "8fc1c2c1145059750af5bc62f05d9540a685c674cad0c2af531ab6bb75a965d8"
SCORES = "f75c5b0242f1528046329997a17e22db2c3f24f6df8701327341e28e41145c27"


def run():
    check(sys.argv[1:]==["check"],"Use python -B run.py check")
    for name,pin in [("shared.holo",POLICY), ("families.holo",FAMILY),
                     ("instruments.holo",TOOLS), ("scores.json",SCORES)]:
        check(digest((PLACE/name).read_bytes())==pin, "Changed "+name)
    for args in [["fit_share.py","check"],["affine.py","freeze","check",POLICY],
                 ["affine.py","answer","check",FAMILY],["check_share.py","check",FAMILY,TOOLS]]:
        subprocess.run([sys.executable,"-B","-s","-u",*args],cwd=PLACE,check=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_shared)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Failed test")


if __name__=="__main__":
    run()

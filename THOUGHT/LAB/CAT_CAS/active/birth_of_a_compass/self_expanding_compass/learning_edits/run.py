"""Reproduce training, commitments, fresh deployments and the independent recount.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import subprocess
import sys
import unittest

from anchor import ROOT, check, checked
import interpret
import test_change

CHAIN = "8d3a09c1b12c00e0e2b0b438817ad9f4fa5382e5183b087d10e52c7d2a4ea7cd"
SEALED = "9e5de02f5b74c3ceed933237b28d5791927b5dc598f9747bb604262090ecdb02"
RESTORED = "d3b234a4cd7cb68988019c2dc09289b855e83ac1fc9b21be13b840f0d7a00e09"
SCORES = "fd1bd4aec5dfd0768cf890d70787c4a20fcc20649f7db40da7b86b2ed4a48805"


def replay(script, *pins):
    subprocess.run([sys.executable, "-B", "-s", "-u", script, "check", *pins],
                   cwd=ROOT, check=True)


def main():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for name, pin in [("lineage.json", CHAIN), ("blind.json", SEALED),
                      ("restored.json", RESTORED), ("scores.json", SCORES)]:
        checked(name, pin)
    replay("cycle_edit.py")
    replay("compete.py", CHAIN)
    replay("measure_edit.py", SEALED)
    replay("assessment.py", CHAIN, SEALED, RESTORED)
    interpret.run(CHAIN, SEALED, SCORES)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_change)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Regression failure")


if __name__ == "__main__":
    main()

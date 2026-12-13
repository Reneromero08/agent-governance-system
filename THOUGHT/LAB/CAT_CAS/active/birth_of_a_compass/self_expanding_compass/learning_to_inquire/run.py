"""Repeat the three cold updates, all frozen trees and the finite deployment audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
import sys
import subprocess
import unittest

from inquiry_base import HOME, checked, check
import test_inquiry

LINEAGE = "f62e639025c7e637bafaa4067265c81cb347a07c42b9d04bb0a70f2df1214c0f"
BLIND = "00a3231cb8a308a7017e9d8bf0686409908e53156318be2637054f4d4311fec0"
COLD = "88202af0cd35e6c5c8eb170bfca8d306497ac749479b14c25fdf6b67e483fccd"
SCORES = "b2d773ea9c3709afe7758c7d94aec24763e5c498c851313146d80597e4efbe47"


def main():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for name, pin in [("lineage.json",LINEAGE), ("blind.json",BLIND),
                      ("cold.json",COLD), ("scores.json",SCORES)]:
        checked(name, pin)
    for name, pins in [("cycle_inquiry",[]), ("inquiry_trial",[LINEAGE]),
                       ("meter_inquiry",[BLIND]), ("audit_inquiry",[LINEAGE,BLIND,COLD])]:
        subprocess.run([sys.executable, "-B", "-s", "-u", name+".py", "check", *pins],
                       cwd=HOME, check=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_inquiry)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Test failed")


if __name__ == "__main__":
    main()

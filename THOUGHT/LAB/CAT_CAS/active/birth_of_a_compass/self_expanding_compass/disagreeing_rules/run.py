"""Verify the frozen choices, unused deployments and cold outcomes in new processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
import subprocess
import sys
import unittest

from relay_rivals import HERE, check, digest
import test_rivals

CHOICES = "70ba17c49d1dc7202b75d2545ba2948a2941fa5cf631e04b1f9fc0c12267cdc0"
TOOLS = "83da8193006231efe2be109169ef6b478331878be02b06c96cc66266dc445b5b"
RESULT = "a0c75baee92c936ed883ae6653245538fc03af9972ad757a6d83c2c9c0f5164a"


def main():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for name, pin in (("choices.holo", CHOICES), ("instruments.holo", TOOLS),
                      ("results.json", RESULT)):
        check(digest((HERE/name).read_bytes()) == pin, "Damaged evidence")
    for script, pins in (("identify.py", []), ("apply_rule.py", [CHOICES]),
                         ("audit_rivals.py", [CHOICES, TOOLS])):
        subprocess.run([sys.executable, "-B", "-s", "-u", script, "check", *pins],
                       cwd=HERE, check=True)
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_rivals)
    check(unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful(), "Negative checks failed")


if __name__ == "__main__":
    main()

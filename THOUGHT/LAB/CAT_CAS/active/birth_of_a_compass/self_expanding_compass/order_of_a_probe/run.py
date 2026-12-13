"""Reproduce the committed search from development evidence and fresh processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "reader.holo":"450d9e36e764c3d9b2c748f049be1aa3e01555d9f83a579ae5fd20662fa4da09",
    "residual.json":"725c9a115fc6f93c54ee424ccd3c5003b4cea257be13f70d322c129569a61f07",
    "picks.holo":"36b306e6b7111b110171dc4113c72afd38e2bdda1de14bb761563e6fca70f4f6",
    "plans.holo":"6b3942dfcfc38f11da654b0a36cf417c78a8a2cccf428361ca9d05f7794f4788",
    "scores.json":"e08663625f7d66c95473c4a399c6ff7ec66e27653c7b2bde9a477513148b0175",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for argv in [["test_order.py"],["order_weights.py","check"],["explain_order.py","check"],
                 ["offer_order.py","check",PINS["reader.holo"]],
                 ["audit_order.py","measure","check",PINS["picks.holo"]],
                 ["audit_order.py","audit","check",PINS["plans.holo"]]]:
        subprocess.run([sys.executable,"-B","-s","-u",*argv],cwd=ROOT,check=True)


if __name__=="__main__":
    run()

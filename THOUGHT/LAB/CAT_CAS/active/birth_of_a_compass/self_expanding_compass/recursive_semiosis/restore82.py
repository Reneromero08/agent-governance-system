"""Recover the first-switch controller before any outcome is observed.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
from pathlib import Path
import sys
from run78 import local, parent, Register, require

packet, tag = local(parent.fetch)("control81")
require(tag == "1a7b519112ce7a2b857e5ecf3ce2c10953a0a84739edfa8987d9b36c77474adc", "lineage")
bank = Register()
bank.store = packet["register"]["stream"]
ids = sorted(set(packet["pages"]))
values = dict(zip(ids, bank.get(ids), strict=True))
decoded = bytes.fromhex("".join(format(values[i], "x") for i in packet["pages"]))
bank.check_parent()
require(decoded + b"\n" == Path(__file__).with_name("fit81.json").read_bytes(), "fit drift")
print("restored", dict(bank.cost))
if len(sys.argv) == 2:
    with Path(sys.argv[1]).open("xb") as out:
        out.write(decoded)

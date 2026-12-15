"""Relearn, reopen, preselect, produce decision trees and grade them in order.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
import sys
from source63 import require
from control63 import teach,choices,acquire
from carrier63 import boot
from audit63 import grade


def main(mode):
    require(mode in ("check","record"),"mode")
    if mode=="check":
        boot("check")
        teach("check")
    choices(mode)
    acquire(mode)
    grade(mode)


if __name__=="__main__":
    main(sys.argv[1])

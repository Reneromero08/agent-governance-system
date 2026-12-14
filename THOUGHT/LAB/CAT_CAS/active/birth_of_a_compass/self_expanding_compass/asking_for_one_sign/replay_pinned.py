"""Verify the original records from the exact historical Wall input without a second checkout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B replay_pinned.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve the decision measurement when another lane advances
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite historical source verification with the original frozen verifier
"""
import subprocess
import sys

import measure
import one_sign as study
sys.path.insert(0,str(study.ROOT))
import verify


class CommittedInput:
    """Implement the frozen reader's one input operation on a Git blob."""

    def read_bytes(self):
        oid = "107d0f3b4b578252ada605bf2e40a25e9e60e08c"
        file = "THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall0_split228_phase_bridge.py"
        raw = subprocess.check_output(["git","show",oid+":"+file],cwd=study.ROOT)
        study.check(study.digest(raw)==study.BASE,"Historical SHA-256 mismatch")
        return raw


def check():
    live = study.WALL
    print("Current Wall",study.digest(live.read_bytes()),"replaying",study.BASE)
    try:
        study.WALL = CommittedInput()
        study.keep("designs.holo","check",study.stored())
        study.keep("results.json","check",study.pack(measure.assess())+b"\n")
        verify.main("check")
    finally:
        study.WALL = live


if __name__=="__main__":
    study.check(sys.argv[1:]==["check"],"Use check")
    check()

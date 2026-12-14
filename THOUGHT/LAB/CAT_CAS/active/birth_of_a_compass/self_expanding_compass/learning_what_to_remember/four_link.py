"""Pinned independent harness. Never import the grader from the planner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action
"""
import sys
from evidence import ROOT,check,digest

SUITE_DIR = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v4'
GENERATOR = '9b658c076a1b14e32eaa7043dbeb0d2ef1862410737ea07d23a26fbde431d2fd'
CHECKER = '40b542264de3a483f300ecb5da3a27582560b90ef04f1bca15c0d3558140aa04'
PUBLIC = '99ed47c8f66d27c80964aa004a634d94acdd0176d6ccd29d29b221e31c37e608'
check(digest((SUITE_DIR/'suite_v4.py').read_bytes())==GENERATOR and
      digest((SUITE_DIR/'verify_suite_v4.py').read_bytes())==CHECKER,'Suite changed')
sys.path.insert(0,str(SUITE_DIR))
from suite_v4 import build_suite_v4,public_suite_v4_digest,BlindSessionV4


def tasks():
    items = build_suite_v4()
    check(len(items)==36 and public_suite_v4_digest(items)==PUBLIC,'Different public cases')
    return items

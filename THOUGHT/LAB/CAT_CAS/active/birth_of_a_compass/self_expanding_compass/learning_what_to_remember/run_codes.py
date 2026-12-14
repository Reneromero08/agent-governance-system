"""Keep the construction, independent enumeration and conditional proofs separate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if argv[1:]!=['check'] or flags.optimize:
        raise SystemExit('use python -B run_codes.py check with assertions')
    for task in ('make_codes','check_codes','joint_lock'):
        launch(task,'check')

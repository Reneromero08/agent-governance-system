"""Provide the missing singular alias before loading the unchanged evaluator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import sys
import remember_policy

# The frozen reader calls this constant PLANS. The evaluator imports
# PLAN. Both files are hash-bound by the already committed family.holo.
remember_policy.PLAN = remember_policy.PLANS
from deploy_remembered import evaluate,plan


if __name__=="__main__":
    phase = sys.argv.pop(1)
    {"plan":plan,"audit":evaluate}[phase](*remember_policy.cli(1))

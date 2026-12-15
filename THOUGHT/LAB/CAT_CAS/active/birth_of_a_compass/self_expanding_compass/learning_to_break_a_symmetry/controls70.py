"""Rivals have the same planner and budgets. Two change the physical menu.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from random import Random

from reader70 import WIRES,menu,plan


def alternatives(task,cold):
    # These two linear laws were suggested after Reader 69. Neither is
    # available to the learner. Both may mix with the inherited sensor.
    x,_,_ = menu(task)
    i,j,k = WIRES.T
    for name,g in (("112",1),("212",2)):
        yield name,None,plan(task,extra=(g*x[:,i]+x[:,j]+2*x[:,k])%4)
    width = task["width"]
    for name,mask in (("old_retry",0),("first",1),("all",(1<<width)-1),
                      ("fixed",Random(980410+width).getrandbits(width)),("swapped",cold)):
        yield name,mask,plan(task,mask=mask)

"""Fit exactly one generation against its own small receiver experiments.

FRAME: bridge
CONSTRUCTION INPUTS: prior neural state, trial simulator and development observations
VERIFICATION INPUTS: new larger histories and separate suite after all edits
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from sys import argv
from evidence import check,seal,ident,source
from memory_teacher import learn
from spare_cold import SIXTEEN,sixteen
from write_memory import update
from reborn import recover


def run(mode,stage,parent,grandparent):
    check(17<=stage<=19,'Unsupported stage')
    if stage==17:
        check(parent==SIXTEEN,'Wrong starting reader')
        net,prior = sixteen()
    else:
        net,prior = recover(stage-1,parent,grandparent)
    check(len(prior)==stage,'Ancestry')
    code,report = learn(prior,stage-17)
    event = dict(previous=ident(prior),code=code,account=report,
                 inputs=source('future_examples.py','merge_language.py','memory_teacher.py',
                    'learn_memory.py','write_memory.py','meter.py','spare_cold.py','MEMORY_PLAN.md'))
    name = 'merge'+str(stage)+'.holo'
    seal(name,mode,update(net,prior,event,stage,parent,mode))


if __name__=='__main__':
    run(argv[1],int(argv[2]),*argv[3:])

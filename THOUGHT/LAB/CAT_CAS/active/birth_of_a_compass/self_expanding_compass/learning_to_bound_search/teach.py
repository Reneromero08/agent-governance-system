"""Construct one program from observed bills, then write only the neural instructions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import emit,source,check,ident
from apprentice import first
from native_store import open_parent,old_code,store,archived_check,parent


def train(mode):
    m = open_parent()
    case = first(old_code(m))
    case['old_builder'] = archived_check(m,case['failure']['table'])
    check(not any(row[-1] for row in case['old_builder']),'Earlier family had a solution')
    case['write'] = store(m,1,case['program']['law'])
    case['sources'] = source('journal.py','apprentice.py','native_store.py','teach.py',
                             'trees.py','METHOD.md','../geometry.py','../growing_rules/grow_planner.py')
    trial = emit('cost.holo',mode,case)
    emit('reader1.holo',mode,dict(weights=m.export(),stage=1,origin=parent.PIN,trial=trial,
                                  state=ident(m.export())))


if __name__=='__main__':
    train(argv[1])

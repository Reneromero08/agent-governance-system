"""Run the two-domain register ablation and verify inverse arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler
"""
from sys import argv,flags
from evidence import check,source,seal
from borrow_questions import inquiry
from verify_reader import theorem
from walk_register import WORDS,controls
from borrow_graph import graph

LAW = 'a89df4cf772f81a7be5b5ba3ed8192a853fb2a44adbaccb8744a42b532e2653f'


def main(mode):
    law,guard = theorem('Borrow',LAW,['undo','shift','restore','loan'],
                        ('M - salt','M + salt'))
    trials = controls()
    print(law['status'],trials,flush=True)
    seal('borrow_rule.holo',mode,dict(law=law,lock=guard,counts=trials,words=WORDS,
         inputs=source('run_borrow.py','walk_register.py','verify_reader.py')))
    graph(mode)
    inquiry(mode)


if __name__=='__main__':
    check(not flags.optimize and argv[1:] in (['check'],['record']),'Use record or check')
    main(argv[1])

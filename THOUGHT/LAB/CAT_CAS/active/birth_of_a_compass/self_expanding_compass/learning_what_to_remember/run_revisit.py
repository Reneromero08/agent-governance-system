"""Compute all changes before scoring. No held-out log or diagnostic enters planning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv,flags
from evidence import check,ident,source,seal
from inquiry_cold import latest,WEIGHTS
from future_questions import Model,CONFLICT
from simulate_earlier_question import plan


def main(mode):
    _,reader = latest()
    runs = []
    for n in (5,7,8,9,10):
        m = Model(reader,n,n+5)
        for name,code in [('learned',tuple(reader[23])),('conflict',CONFLICT)]:
            result = plan(m,code)
            print(n,name,result['resolved'],[(len(h),q) for h,q in result['changes']][:15],
                  result['work'],flush=True)
            runs.append((n,name,result))
    seal('revisit.holo',mode,dict(plans=runs,origin=WEIGHTS,code=ident(reader),
         inputs=source('REVISIT_PLAN.md','run_revisit.py','simulate_earlier_question.py','future_questions.py',
                       'error_language.py','sensor_program.py','inquiry_cold.py')))


if __name__=='__main__':
    check(not flags.optimize and argv[1:] in (['record'],['check']),'Use check')
    main(argv[1])

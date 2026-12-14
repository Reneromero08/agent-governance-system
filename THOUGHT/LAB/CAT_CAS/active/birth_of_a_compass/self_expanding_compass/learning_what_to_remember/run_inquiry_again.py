"""Check training, both verifier versions, current weight interpretation and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['transfer']):
        raise SystemExit('Use python -B run_inquiry_again.py check with assertions')
    if argv[1]=='check':
        for step in ('learn_inquiry_again','inquiry_history','reliable_cold','inquiry_cold',
                     'question_meaning'):
            launch(step,'check')
    launch('score_inquiry_again','check')

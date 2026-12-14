"""Run the residual fit, proof, regression and matched replay in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_loan.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_loan','loan_cold','loan_history'):
            launch(name,'check')
    launch('loan_trial','record' if argv[1]=='collect' else 'check')

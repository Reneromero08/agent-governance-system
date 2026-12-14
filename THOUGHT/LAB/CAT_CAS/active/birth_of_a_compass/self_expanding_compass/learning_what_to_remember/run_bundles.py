"""Run each fit, recovery, acquisition and judgment in a separate process.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from sys import argv,flags
from evidence import ROOT,digest
from play import launch


if __name__=='__main__':
    if argv[1:] not in (['check'],['collect'],['transfer']) or flags.optimize:
        raise SystemExit('use python -B run_bundles.py check with assertions')
    if argv[1]=='check':
        launch('learn_bundles','check')
        launch('bundle_cold','check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('bundle_deploy',mode)
    launch('bundle_judge',mode,digest((ROOT/'bundle_choices.holo').read_bytes()))

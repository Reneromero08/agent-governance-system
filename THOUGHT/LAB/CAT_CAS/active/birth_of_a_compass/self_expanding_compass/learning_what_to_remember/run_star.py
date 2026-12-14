"""Check the geometry of the projection and test the predeclared fifth budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['collect'],['check']):
        raise SystemExit('Use python -B run_star.py check with assertions')
    if argv[1]=='check':
        launch('star_audit','check')
    launch('star_trial','record' if argv[1]=='collect' else 'check')

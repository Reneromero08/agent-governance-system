"""Execute the frozen measurement rule on anonymous rows from a pipe.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
import json
import sys

from last_layer import evaluate

if __name__=="__main__":
    language,cursor,program,work = json.load(sys.stdin)
    rows = [evaluate(problem,language,cursor,program,salt) for problem,salt in work]
    json.dump(rows,sys.stdout,separators=(",",":"),sort_keys=True)

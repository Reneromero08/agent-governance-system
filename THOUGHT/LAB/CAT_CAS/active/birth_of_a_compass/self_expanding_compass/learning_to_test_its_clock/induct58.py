"""Try to break a calendar with hypothetical erasures. No archived observations.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
import sys
from pathlib import Path
from collections import Counter
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calendar58 import encode,design,challenges,START,REGULAR,UNIFORM,profile,quality,decode


def fit(level):
    work = Counter()
    source = list(challenges(581419))
    work["draws"] += 4*840*3
    plan,path = design(level,source,work)
    if decode(encode(plan))!=plan:
        raise ValueError("encoding")
    # Additional erasures after selection. No feedback path.
    valid = Counter()
    diag = {}
    for k,x in (("chosen",plan),("initial",START),("regular",REGULAR),("random",UNIFORM)):
        rows = []
        for seed in range(582201,582217):
            row = profile(x,list(challenges(seed)),valid)
            rows.append([*quality(row,level),sum(h>=level for h,d,j in row)])
        diag[k] = rows
    valid["draws"] += 4*16*4*840*3
    return dict(program=encode(plan),path=path,work=dict(work),diagnostics=diag,extra=dict(valid))


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))

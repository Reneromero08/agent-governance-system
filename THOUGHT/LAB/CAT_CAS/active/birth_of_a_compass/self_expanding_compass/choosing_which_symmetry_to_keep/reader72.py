"""One pair of priced replies at a time. No teacher or generator import.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rules72 import Budget,arrange


def calibrate(p,e,rule,recipe,ask):
    q = p**e
    u,g = [],[]
    budget = Budget(p,e,rule)
    for i in range(q):
        left,right = ask(i)
        if any(type(x)!=int or not 0<=x<q for x in (left,right)):
            return dict(kind="invalid",paid=2*(i+1))
        u.append(left)
        g.append((right-left)%q)
        n = budget.add(g[-1])
        if n>q:
            return dict(kind="blocked",paid=2*(i+1),required=n)
    z = arrange(g,p,e,recipe)
    response = [(v-w)%q for v,w in zip(z,u,strict=True)]
    return dict(kind="build",paid=2*q,program=response)


def query(i):
    print(json.dumps(dict(ask=i)),flush=True)
    return json.loads(input())


if __name__=="__main__":
    method = json.loads(input())
    for line in sys.stdin:
        p,e = json.loads(line)
        r = calibrate(p,e,method["rule"],method["recipe"],query)
        print(json.dumps(dict(done=r)),flush=True)

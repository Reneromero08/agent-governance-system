"""Tiny exhaustive reference, pilot-only seeds and adversarial failure modes.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from functools import reduce
from itertools import product
from operator import xor

from reader70 import compile_sign,observe,plan
from rig70 import decoys,fresh
from score70 import certify,physical


def unit():
    count = 0
    for n in (1,2,3):
        for k in range(5):
            for equations in product(range(1<<n),repeat=k):
                truth = [x for x in range(1<<n) if all((x&a).bit_count()%2 for a in equations)]
                ans = compile_sign(equations)
                if truth:
                    assert ans["mask"] in truth and len(truth)==1<<(n-ans["rank"])
                else:
                    ids = ans["odd"]
                    assert len(ids)%2 and not reduce(xor,(equations[i] for i in ids))
                count += 1
    print("exhaustive systems",count)
    codes = []
    pilots = [fresh(d,i,78123) for d in (8,16,32,64) for i in range(3)]
    for task in [*decoys(),*pilots]:
        obs = observe(task)
        certify(task,obs)
        out = physical(task,obs["old"])
        if obs["kind"]=="write":
            m = obs["mask"]
            out = physical(task,plan(task,mask=m),m)
        codes.append((obs["kind"],out["ok"]))
    print("decoys",codes[:7],"pilot",codes[7:])
    assert codes[:7]==[("open",0),("keep",1),("write",0),("write",1),("conflict",0),
                       ("conflict",0),("keep",1)]


if __name__=="__main__":
    unit()

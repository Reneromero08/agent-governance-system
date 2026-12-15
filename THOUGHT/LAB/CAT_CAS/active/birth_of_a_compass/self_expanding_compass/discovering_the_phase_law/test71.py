"""Small independent systems and an out-of-sweep deployment.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""

from itertools import product
from math import gcd
from discover71 import clash,choose
from sweep71 import bench,rig,panels
from replay71 import failures,verify,verify_program
from deploy71 import trial


def unit():
    count = 0
    for q in (2,3,4):
        for a,b in product(range(q),repeat=2):
            grid = bench(q,a,b)["grid"]
            for f in product(range(q),repeat=q):
                raw = [(t+d)%q for t,d in product(range(q),repeat=2)]
                new = [(f[(t+a*d)%q]+b*d)%q for t,d in product(range(q),repeat=2)]
                truth = len(set(zip(raw,new)))!=q*q
                assert bool(clash(grid,f))==bool(failures(q,a,b,f))==truth
                count += 1
    print("table checks",count)
    count = 0
    for q in range(2,16):
        for a,b,k in product(range(q),repeat=3):
            c = (1-a)*k-b
            assert sum((c*s)%q==0 for s in range(q))==gcd(c,q)
            count += 1
    print("kernel counts",count)
    for a,b in ((0,-1),(0,2),(-1,1),(1,0)):
        spec = (3,a,b)
        dev = rig(*spec,seed=615)
        info = choose(dict(bench=dev,memory=[0,1,2]))
        verify_program(spec,info,dev["mix"])
        task = panels(3,41,652)
        arms = {k:info[k].get("table") for k in ("transfer","erased")}
        p = trial(dict(panel=task,grid=dev["grid"],arms=arms))
        print("pilot",spec,verify(task,spec,arms,p))


if __name__=="__main__":
    unit()

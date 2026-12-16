"""Anonymous perturbation table for the log-amplitude wiring. No archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
import random
import json


def rig(seed=276,n=26):
    r = random.Random(seed)
    sites = list(range(2*n))
    left,right,passive = [r.sample(sites,len(sites)) for _ in range(3)]
    order = r.sample(range(2*n+2),2*n+2)
    if r.randrange(2):
        order[-2:] = order[-2:][::-1]
    return left,right,passive,order


def table(seed=276,n=26):
    left,right,passive,order = rig(seed,n)
    def response(i,j,p,q):
        # Changes in corrected log difference when one knob advances by
        # one log unit. A common log amplitude never changes the reading.
        a = [0]*len(order)
        a[order[i]] += 1
        a[order[j]] -= 1
        a[order[2*n+p]] += 1
        a[order[2*n+q]] -= 1
        return a
    return dict(passive=[response(i,j,i//n,j//n) for k,i in enumerate(passive) for j in passive[:k]],
                active=[response(i,j,0,1) for i in left for j in right])


if __name__=="__main__":
    print(json.dumps(table()))

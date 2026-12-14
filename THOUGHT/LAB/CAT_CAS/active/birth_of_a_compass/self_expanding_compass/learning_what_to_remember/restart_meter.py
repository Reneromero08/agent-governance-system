"""No labels cross the fixture boundary, including on a linked experiment.

FRAME: bridge
CONSTRUCTION INPUTS: two sets of twenty-four distinct questions, shared-identity request bit
VERIFICATION INPUTS: held-out alternative disturbances and independent-device controls
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from random import Random
from evidence import check
from unlabeled_meter import bill


def exposure(round_id,linked,left,right,seed,device_mode='original'):
    check(len(set(left+right))==48 and len(left)==len(right)==24,'Repeated question')
    rng = Random(6010245+seed*1017+round_id*21001)
    a = (rng.randrange(1,64),rng.randrange(2))
    b = (rng.randrange(1,64),rng.randrange(2))
    if linked:
        b = a
    pair = []
    for j,(queries,state) in enumerate(zip((left,right),(a,b),strict=True)):
        f = rng.randrange(24)
        faults = [] if rng.randrange(5)==0 else [f]
        if device_mode=='burst' and faults and f<23 and rng.randrange(2):
            faults.append(f+1)
        if device_mode=='early':
            faults = [0] if faults else []
        if device_mode=='clean':
            faults = []
        pair.append(bill(6,queries,701044+seed*30000+2*round_id+j,*state,faults))
    return pair

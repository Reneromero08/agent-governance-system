"""Unseen banks. The controller receives only the width, cap and an anonymous query.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from random import Random
from bundle_rig import Rig


def schedules():
    for n in (8,16,32,64,128):
        for k,style in enumerate(('sum','max','square')):
            for j in range(4):
                yield n,style,20805000+n*200+k*10+j,j%2+1,3+j%2*2,2+j
    for n in (16,32,64,128):
        for j in range(2):
            yield n,'max',33883000+10*n+j,3,5,4


def construct(task,alternate=None):
    n,style,seed,active,q,depth = task
    order = list(range(n))
    rng = Random(seed+51)
    rng.shuffle(order)
    # A physical tie is present even when the working switch lies
    # elsewhere. All banks within an old equivalence class share it.
    link = order[:max(active,2)]
    live = order[-1] if active==1 else order[0]
    if alternate is not None:
        live = alternate
    return Rig(n,q,depth,seed,live,link,style)


def limit(n):
    return 2*(n-1).bit_length()+1

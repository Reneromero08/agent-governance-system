"""Hold the physical bank law fixed. Change alphabet, depth, width and linkage.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from random import Random
from bundle_rig import Rig


def schedule():
    for n in (16,32,64,128,256):
        for k in (1,2,3,4,7,11):
            for j in range(1 if n==256 else 2):
                yield n,k,68411100+100*n+3*k+j


def build(task):
    n,k,seed = task
    rng = Random(seed)
    choices = rng.sample(range(n),max(2,k)+1)
    live = choices[-1] if k==1 else choices[0]
    return Rig(n,rng.choice((3,5,7,11)),rng.choice((1,3,4,6)),seed,live,
               choices[:-1],rng.choice(('sum','square','max')))


def caps(n):
    log = (n-1).bit_length()
    return dict(original=2*log+1,medium=6*log+4,wide=2*n)

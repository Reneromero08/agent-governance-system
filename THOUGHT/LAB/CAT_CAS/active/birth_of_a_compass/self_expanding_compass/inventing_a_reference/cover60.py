"""Post-grade sharpness of the contiguous cover and limits of that certificate.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
import sys
from collections import Counter
from source60 import HERE,require,pin,seal

TARGET = range(4096,4224)


def missing(start,n,h):
    seen = {t%h for t in range(start,start+n)}
    return next((t for t in TARGET if t%h not in seen),None)


def trial(mode):
    # For a block of length n<h, a target longer than its
    # remaining suffix includes an uncovered residue. A maximal
    # omitted residue can never be recovered by wrapping twice.
    require(all(missing(3457,383,h) is None for h in range(1,640)),"sufficient")
    # Every shorter allowed block extends to a 382-block over
    # [0,4063). For each start give a concrete absent cell.
    blocked = Counter()
    for start in range(4063-382+1):
        h = next(h for h in range(639,382,-1) if (4096-start)%h>382-128)
        require(missing(start,382,h) is not None,"shorter")
        blocked[h] += 1
    # Shortcuts involving integer multiples require the exact
    # next integer multiple above n, not an unrounded estimate.
    d = 45
    bound = (639//d)*d
    naive = (bound+128-d+1)//2
    lost = missing(4096-bound,naive,360)
    require(lost is not None,"rounding")
    # A joint forecast needs more than a full cover in each
    # frame. Construct two periodic signals with different
    # explanations for a single activated past date.
    t = 3457
    h,k = 638,639
    pulses = [[int((s-t)%w==0) for s in range(3457,4224)] for w in (h,k)]
    require(pulses[0][:383]==pulses[1][:383] and pulses[0][-128:]!=pulses[1][-128:],"ambiguity")
    result = dict(code=pin(HERE/"cover60.py"),minimum=383,checked=sum(blocked.values()),
           witnesses=sorted(blocked.items()),rounding=[d,bound,naive,360,lost],
           indistinguishable=[h,k,t,t+h,t+k])
    print("block",result["checked"],result["rounding"],result["indistinguishable"],flush=True)
    seal("cover60",result,mode)


if __name__=="__main__":
    trial(sys.argv[1])

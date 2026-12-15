"""Expanded model check on paid signs, with kernels adapted from OpenCode Go Flash.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from lesson52 import WINDOW,HORIZON,require
from distances50 import distances

MASK = (1<<HORIZON)-1


def survivors(events,work):
    """Check every multiple, even if no paid pair has distance d."""
    if events:
        same,opposite = distances(events,work)
        hi = events[-1][0]-events[0][0]
    else:
        same = opposite = hi = 0
    out = []
    for d in range(57,640):
        pos = neg = True
        work["widths"] += 4
        for j in range(d,hi+1,d):
            odd = (j//d)&1
            bit = 1<<j
            work["multiple"] += 7+3*(1+j//64)
            if opposite&bit:
                pos = False
                if not odd:
                    neg = False
            if same&bit and odd:
                neg = False
            if not (pos or neg):
                break
        if neg:
            out.append((d,-1))
        if pos:
            out.append((d,1))
    return out


def target_masks(positive,negative,d,p):
    """Align every earlier observation with every reachable target."""
    seen = positive|negative
    require(0<=positive and 0<=negative and not positive&negative and
            seen.bit_length()<WINDOW and d>0 and p in (-1,1),"invalid mask")
    if not seen:
        return 0,0
    last = seen.bit_length()-1
    start_k = (WINDOW-last+d-1)//d
    plus = minus = 0
    for k in range(start_k,(WINDOW+HORIZON-1)//d+1):
        offset = WINDOW-k*d
        if offset>=0:
            up = (positive>>offset)&MASK
            down = (negative>>offset)&MASK
        else:
            up = (positive<<(-offset))&MASK
            down = (negative<<(-offset))&MASK
        if p==-1 and k&1:
            up,down = down,up
        plus |= up
        minus |= down
    require(not plus&minus,"conflicting target signs")
    return plus,minus

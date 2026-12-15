"""Compress self-masked histories. Isolated, no simulator, solution, forecast, or grade input.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter
from math import gcd
from pathlib import Path
from random import Random
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from clock53 import deletion,score,check

TOP = 639
LOW = 57
REPEATS = 4


def packed(events):
    up = down = 0
    prev = -1
    for t,x in events:
        check(type(t) is int and type(x) is int and prev<t<=4094 and x in (-1,1))
        if x>0:
            up |= 1<<t
        else:
            down |= 1<<t
        prev = t
    return up,down


def costs(bits,d,work):
    # Fold the even and odd blocks separately, then choose their relative orientation.
    a,b = bits
    offset = 2*d
    length = max(a.bit_length(),b.bit_length())
    steps = 0
    while offset<length:
        a |= a>>offset
        b |= b>>offset
        offset *= 2
        steps += 1
    mask = (1<<d)-1
    even,odd = a&mask,(a>>d)&mask
    other,alt = b&mask,(b>>d)&mask
    occupied = (even|odd|other|alt).bit_count()
    work["widths"] += 1
    work["limbs"] += (4*steps+20)*(1+length//64)
    return occupied,((1,((even|odd)&(other|alt)).bit_count()),
                     (-1,((even|alt)&(other|odd)).bit_count()))


def explain(events,work):
    """Least width with no disagreement. Skip short clocks and uncovered cases."""
    bits = packed(events)
    work["pack"] += len(events)
    for width in range(1,TOP+1):
        occupied,options = costs(bits,width,work)
        for sign,bad in options:
            if not bad:
                if width<LOW or occupied==len(events):
                    return None
                return width,sign,occupied
    return None


def remove(events,exact,work):
    """Find the cheapest strict compression by erasing exceptions to a shorter law."""
    width,sign,size = exact
    bits = packed(events)
    work["pack"] += len(events)
    best = size
    result = None
    for d in range(LOW,width):
        occupied,options = costs(bits,d,work)
        for p,bad in options:
            if not bad or score(len(events),occupied,bad)>=best:
                continue
            used,mask = deletion(events,d,p)
            work["scalar"] += len(events)
            check(used==occupied and len(mask)>=bad)
            value = score(len(events),used,len(mask))
            if value<best:
                g = gcd(width,d)
                best = value
                result = (width//g,d//g,p,sign),d,mask,size-best
    return result


def permute(events,exact,rng,work):
    d,p,_ = exact
    cells = {}
    for t,x in events:
        r = t%d
        v = x*p**(t//d%2)
        check(cells.setdefault(r,v)==v)
    signs = list(cells.values())
    rng.shuffle(signs)
    word = dict(zip(cells,signs,strict=True))
    work["permute"] += 2*len(events)+len(signs)
    return [(t,word[t%d]*p**(t//d%2)) for t,x in events]


def encode(rule):
    a,b,p,q = rule
    return list((a+(b<<10)+((p==1)<<20)+((q==1)<<21)).to_bytes(3,"little"))


def decode(data):
    check(len(data)==3)
    k = int.from_bytes(bytes(data),"little")
    a,b = k&1023,(k>>10)&1023
    check(1<=b<a<=TOP and gcd(a,b)==1 and k>>22==0)
    return a,b,1 if k&(1<<20) else -1,1 if k&(1<<21) else -1


def induce(histories):
    counts = [Counter() for _ in range(REPEATS+1)]
    rng = Random(5328509)
    work = Counter()
    certificates = []
    included = 0
    for index,events in enumerate(histories):
        exact = explain(events,work)
        if not exact:
            continue
        included += 1
        for row,bucket in enumerate(counts):
            data = permute(events,exact,rng,work) if row else events
            found = remove(data,exact,work)
            if found:
                rule,d,mask,saved = found
                bucket[rule] += 1
                if not row:
                    keep = [(t,x) for t,x in events if t not in set(mask)]
                    check(deletion(keep,d,rule[2])[1]==[] and deletion(events,*exact[:2])[1]==[])
                    work["certify"] += len(events)*(2+len(mask))
                    certificates.append([index,exact,rule,d,mask,saved])
    modes = [max(c.values(),default=0) for c in counts]
    threshold = max(modes[1:])
    choose = sorted(k for k,v in counts[0].items() if v==modes[0] and v>threshold)
    program = encode(choose[0]) if len(choose)==1 else []
    return dict(eligible=included,modes=modes,program=program,rule=decode(program) if program else [],
                frequency=[sorted(c.items()) for c in counts],work=work,certificates=certificates)


if __name__=="__main__":
    print(json.dumps(induce(json.load(sys.stdin))))

"""An unsigned receipt at a new category must be forced by every surviving teacher.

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
from collections import Counter


def check(ok):
    if not ok:
        raise ValueError("bad teaching set")


def certify(seq,high,bill,*,score=False):
    """No fitted parent period is given. Use the complete bounded family."""
    check(type(high) is int and high>0)
    events,blanks = [],[]
    last = -1
    for t,a,s,f,x in seq:
        check(last<t and a in (16,17) and x in (-1,0,1) and 0<=s<=4 and 0<=f<1024)
        last = t
        if x:
            events.append((t,x))
        else:
            blanks.append(t)
    bill["split"] += len(seq)
    if not blanks or not events:
        return 0 if score else {}
    # Bit j of same (opposite) means some paid signs j apart agree (disagree).
    positive = negative = same = opposite = 0
    prev = events[0][0]
    for t,x in events:
        gap = t-prev
        positive <<= gap
        negative <<= gap
        a,b = (positive,negative) if x==1 else (negative,positive)
        same |= a
        opposite |= b
        if x==1:
            positive |= 1
        else:
            negative |= 1
        bill["shift"] += 5*(1+(t-events[0][0])//64)
        prev = t
    span = events[-1][0]-events[0][0]
    limbs = 1+span//64
    forbidden = {1:opposite,-1:same}
    forced = None
    best = 0
    # A single wide compatible clock with an unobserved cell can reject a label.
    for d in range(high,0,-1):
        for p in (1,-1):
            bill["width"] += 1
            for j in range(1,span//d+1):
                bill["conflict"] += 4+limbs
                if (forbidden[p if j%2 else 1]>>(d*j))&1:
                    break
            else:
                fixed = {t%d:x*(p if (t//d)%2 else 1) for t,x in events}
                bill["fit"] += 4*len(events)
                if score:
                    best = max(best,len(events)-len(fixed))
                    bill["score"] += 2
                    continue
                todo = blanks if forced is None else forced
                current = {}
                for t in todo:
                    y = fixed.get(t%d,0)*(p if (t//d)%2 else 1)
                    if y and (forced is None or forced[t]==y):
                        current[t] = y
                bill["filter"] += 5*len(todo)
                forced = current
                if not forced:
                    return {}
    return best if score else (forced or {})


def encode(rules):
    check(len(rules)<=6)
    out = [len(rules)]
    for s,f,r in rules:
        check(0<=s<=4 and 0<=f<1024 and r in (1,-1))
        out.extend([s+8*(r>0)+16*(f//256),f%256])
    return out


def decode(raw):
    k,*code = raw
    check(0<=k<=6 and len(code)==2*k and all(type(v) is int and 0<=v<256 for v in raw))
    rules = []
    for key,b in zip(code[::2],code[1::2],strict=True):
        rules.append((key%8,b+256*(key//16),1 if key&8 else -1))
    check(len(set((s,f) for s,f,_ in rules))==k and encode(rules)==list(raw))
    return tuple(rules)

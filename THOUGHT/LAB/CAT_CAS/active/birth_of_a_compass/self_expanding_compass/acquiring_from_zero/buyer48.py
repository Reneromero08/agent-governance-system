"""Ask the rival clocks from an empty transcript. No initial clock is required.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from pathlib import Path
import sys
from random import Random

sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"generating_refutations"))
from rivals47 import check,project,query,update,act,LIMIT

WINDOW = 4096
# A unit is one quarter of the available history calendar.
STARTS = (0,1024,2048,3072)
TAILS = (16,32,64)


def encode(atoms,program):
    threshold,delay,tail,masks = program
    check(len(atoms)<=1 and 1<=len(masks)<=6)
    record = [threshold,delay,tail,len(masks),*masks]
    for site,fee,relation in atoms:
        check(0<=site<=4 and 0<=fee<1024 and relation in (-1,1))
        record.extend([site+8*(relation>0)+16*(fee//256),fee%256])
    return record


def decode(record):
    check(all(type(x)==int and 0<=x<256 for x in record))
    t,d,h,k,*data = record
    check(t in (1,2,4,8,112) and 0<=d<len(STARTS) and h in TAILS and 1<=k<=6)
    check(len(data) in (k,k+2))
    masks = data[:k]
    check(masks==sorted(set(masks)))
    atoms = []
    if len(data)>k:
        b,lo = data[k:]
        atoms = [[b%8,256*(b//16)+lo,1 if b&8 else -1]]
    result = [t,d,h,masks]
    check(encode(atoms,result)==list(record))
    return atoms,result


def opening(index,masks):
    return 16+(sum((index&m)==m for m in masks)&1)


def agree(family,span,work):
    if not family:
        return None
    work["examine"] += len(family)
    if any(r["holes"] for r in family):
        return None
    first = family[0]
    for other in family[1:]:
        for t in range(span+1,span+129):
            work["compare"] += 2
            if project(first,t)!=project(other,t):
                return None
    d = len(first["cycle"])
    work["emit"] += d
    return [first["p"],[project(first,span+i) for i in range(d)]]


def play(program,terms,observe,budget=256,style="compiled",coin=0):
    """All indices in the family count from the opening. Only observe sees jobs."""
    threshold,delay,tail,masks = program
    check(0<=delay<4 and 0<tail<budget-1 and budget<=640)
    skip = STARTS[delay]
    span = WINDOW-1-skip
    cap = budget-tail-1
    family = [dict(p=p,cycle=[0]*d,holes=d) for d in range(1,LIMIT+1) for p in (1,-1)]
    work = Counter(timer=WINDOW-1,init=2*sum(range(1,LIMIT+1))+4*LIMIT)
    rng = Random(coin) if style=="random" else None
    visits = Counter()
    early = used = emitted = coded = 0
    sealed = False
    for audit in (False,True):
        ticks = range(span-tail,span) if audit else range(span-tail)
        for t in ticks:
            if not family or (not audit and (early>=cap or sealed)):
                break
            split,r,y = query(family,t,work)
            if not audit and not split:
                continue
            d = len(r["cycle"])
            q,j = divmod(t,d)
            key = (d,r["p"],j)
            if not split:
                a = 16+int(y<0)
                work["audit"] += 3
            elif len(family)>threshold and style!="first":
                if style=="random":
                    a = 16+rng.randrange(2)
                    work["coin"] += 2
                else:
                    a = opening(coded,masks)
                    work["circuit"] += 2*len(masks)+1
                coded += 1
            else:
                a = act(terms,r["p"],q,visits[key])
                work["action"] += 5+2*len(terms)
            visits[key] += 1
            work["lookup"] += 4
            x = observe(skip+t,a)
            check(x in (-1,0,1))
            early += int(not audit)
            used += 1
            if not x:
                continue
            emitted += 1
            family = update(family,t,x,work)
            if not audit and family:
                sealed = bool(agree(family,span,work))
    pred = agree(family,span,work)
    check(early<=cap and used<=budget-1)
    return pred,dict(used=used,early=early,opening=coded,nonblank=emitted,live=len(family),
                     remaining=sum(r["holes"] for r in family),work=dict(work))

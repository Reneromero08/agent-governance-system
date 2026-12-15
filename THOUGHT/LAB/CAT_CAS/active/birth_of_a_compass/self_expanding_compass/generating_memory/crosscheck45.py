"""Independently replay the two physical buyers and score their exact bills.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter

from link45 import (masked_replay, historical, checksum, pick, fetch, halves, require,
                    FUTURE, PRIMARY, b, join)
from fork45 import recall
from pair45 import START, N, LONG, orders
from peer45 import window


def clean(a,s,f):
    return (2*a-33) if s in (1,2) and f!=37 else 0


def rebuild(book,size,compiled):
    # Decode the fixed observation and memory instructions only. No calls
    # to the action compiler, buyer, scheduler, or export function.
    cost,trail,_ = masked_replay(book[:size],(16,96,56,1))
    seed,work = recall([clean(*row) for row in trail],(4,1,1,0),18)
    cost += work+3*size+len(book)-1-size
    last = trail[-1][0]
    log = []
    pred = None
    if seed:
        p = seed["p"]
        cell = seed["cycle"].copy()
        d = len(cell)
        visits = Counter()
        cost += 3*d
        for t in range(size,len(book)-1):
            cost += 1
            turns,j = divmod(t-size,d)
            if t<len(book)-65 and (cell[j] or len(log)>=640-size-65):
                continue
            sign = (-1)**(visits[j]+1)
            visits[j] += 1
            phase = p**turns
            a = 17 if sign*(phase if compiled else 1)>0 else 16
            f,s = book[t][2][a],book[t][3][a]
            log.append((t,a,s,f))
            cost += f+(last!=a)+1+3+4+9*compiled
            last = a
            seen = clean(a,s,f)*phase
            if seen:
                if cell[j] and seen!=cell[j]:
                    break
                cell[j] = seen
        else:
            if all(cell):
                offset = len(book)-1-size
                pred = [p,[cell[t%d]*p**(t//d) for t in range(offset,offset+d)]]
    terminal = book[-1][2][last]
    return ([pred,size+len(log)+1,cost+terminal+1,int(bool(pred))],
            checksum([trail,log,last,terminal]))


def verify():
    archive,ref = fetch("pair_predictions45")
    grades,_ = fetch("pair_results45")
    require(grades["source"]==ref and len(archive["records"])==N,"grade reference")
    code,rule,*_ = historical()
    results = Counter()
    costs = Counter()
    ups = Counter()
    regress = Counter()
    n = 0
    for i,bag in enumerate(archive["records"]):
        seed = START+10*i
        source = window(seed,code,rule,4096)
        future = halves(seed+2,FUTURE,code,rule)
        for kind,sides in orders(seed):
            _,full = pick(source,sides[LONG-4096:LONG])
            _,next_book = pick(future,sides[LONG:])
            for tag,span,size in (("near",1280,320),("wide",4096,416)):
                ok = []
                for style in ("old","compiled"):
                    key = tag+"_"+style
                    row,trace = rebuild(full[-span:],size,style=="compiled")
                    require(trace==bag[kind]["queries"][key]["trace"] and
                            row==bag[kind]["terms"][key],"independent replay failed")
                    n += 1
                    if kind not in PRIMARY:
                        continue
                    baseline = join(next_book)
                    price = baseline
                    passed = False
                    if row[0]:
                        p,pattern = row[0]
                        future_signs = []
                        while len(future_signs)<=FUTURE:
                            future_signs.extend(pattern)
                            pattern = [v*p for v in pattern]
                        bits = [int(z>0) for z in future_signs[1:FUTURE+1]]
                        price = b.bill(next_book,[16+x for x in bits])+1
                        passed = bits==sides[LONG:] and price<baseline
                    costs[key] += price+row[2]
                    results[key] += int(passed)
                    ok.append(passed)
                if ok:
                    ups[tag] += int(ok==[False,True])
                    regress[tag] += int(ok==[True,False])
    for key,total in results.items():
        score = grades["summary"][key]
        require((total,costs[key])==(score["verified"],score["bill"]),"wrong total")
    print("matched traces",n,"scores",results,"bills",costs,"gained",ups,"lost",regress)


if __name__=="__main__":
    verify()

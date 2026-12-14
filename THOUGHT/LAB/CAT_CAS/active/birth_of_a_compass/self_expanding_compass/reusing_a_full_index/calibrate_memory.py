"""Check a unique late match, duplicate records, and complete and truncated layers on small maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from collections import Counter
from itertools import product

from cursors import LIMIT,check,combine,represent
from forge import Recipe,Family,dual
from reuse import run,layer,try_layer


def late(expr,period,models,join,code):
    # Each of the last four taps reads a distinct pair of required
    # bits. All earlier taps read at most one. Any four-tap solution
    # has to consist of exactly those last four.
    n = 50
    A = [1<<i for i in range(n)]+[1<<(8+j%42) for j in range(48)]
    A += [3<<(2*j) for j in range(4)]
    r = represent([n,[],dual([255],n),A],expr,period)
    logs = run(r,models,join,code,full=True)["arms"]
    new = logs["learned"]
    check(new["mask"]==15<<98 and r.incumbent.bit_count()==8 and
          not logs["parent"]["mask"] and new["log"][-1][1]>1,"No late witness")
    return dict(initial=r.incumbent,expected=15<<98,results=logs)


def finite(join,code):
    counts = Counter()
    for m in range(1,6):
        for seq in product(range(4),repeat=m):
            fam = Family(seq,2)
            costs = {}
            for x in range(1,1<<m):
                t = combine(seq,x)
                costs[t] = min(costs.get(t,m),x.bit_count())
            counts["systems"] += 1
            for target in (1,2,3):
                if target not in costs:
                    counts["unreachable"] += 1
                    continue
                r = Recipe(seq,fam,0,target,[],[])
                for slots in (1,2,3,5):
                    for k in range(1,costs[target]+1):
                        op = layer(m,k,slots,join,code,"learned")
                        bill,peak,groups,hit = try_layer(r,join,code,slots,LIMIT,op,"learned")
                        check(peak<=slots and (hit is not None)==(k==costs[target]),"Bad cardinality")
                        if hit is not None:
                            check(hit.bit_count()==k and combine(seq,hit)==target,"False result")
                            counts["solved"] += 1
                        else:
                            check(bill==op[0],"Skipped a required comparison")
                        reduced = try_layer(r,join,code,slots,bill-1,op,"learned")
                        check(reduced[3] is None and reduced[0]==bill-1,"Broken truncation")
                        counts["cuts"] += 1
                        counts["wrapped"] += int(groups>1)
                        # On very small systems the price comparison often
                        # prefers direct enumeration. Force the split too.
                        if k==2:
                            forced = [m+((m+slots-1)//slots)*m,1,1]
                            v,peak,rounds,value = try_layer(r,join,code,slots,LIMIT,forced,"learned")
                            check(0<v<=forced[0] and peak<=slots and value is not None and
                                  value.bit_count()==2 and combine(seq,value)==target,"Bad split")
                            interrupted = try_layer(r,join,code,slots,v-1,forced,"learned")
                            check(interrupted[3] is None and interrupted[0]==v-1,"Bad partial split")
                            counts["forced"] += 1
                            counts["forced_wrap"] += int(rounds>1)
    return dict(counts)

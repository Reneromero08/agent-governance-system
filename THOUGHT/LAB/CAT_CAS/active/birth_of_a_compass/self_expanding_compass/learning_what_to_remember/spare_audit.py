"""After scoring, execute every last-branch transcript without a hidden switch bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from itertools import product
from collections import Counter
from sys import argv
from evidence import check,take,seal,source,ident
from short_budget import final_group
from spare_check import FIT,PREVIOUS

SCORE = '38f124ea865cc124068409abbc1d6e6c5b50713e559bea469bf1f3627b1b9def'


def audit(b,t,edit):
    # After the inherited comparison, the optional group is nonempty.
    # Enumerate answers and recover the implicit support interval. This
    # checks actual early returns without using the predicted count.
    universe = set(range(b))
    leaves = {}
    for bits in product((0,1),repeat=t):
        steps = []
        def ask(group):
            z = bits[len(steps)]
            steps.append((tuple(sorted(group)),z))
            return z
        answer = final_group(sorted(universe),t,edit,ask)
        high = universe.copy()
        hits = [universe]
        for query,bit in steps:
            if bit:
                hits.append(set(query))
            else:
                high.difference_update(query)
        if not all(high&s for s in hits):
            continue
        # A member is compulsory iff removing it from the maximum
        # feasible support falsifies at least one positive clause.
        low = {j for j in high if any(not (s&(high-{j})) for s in hits)}
        check(answer==(sorted(low) if low==high else None),'Incorrect verdict')
        leaves[tuple(steps)] = answer
    closed = [out for out in leaves.values() if out is not None]
    check(len({tuple(s) for s in closed})==len(closed)==t and
          all(len(s)==1 for s in closed),'Unexpected usable capacity')
    return dict(b=b,t=t,leaves=len(leaves),closed=closed,tree=ident(list(leaves.items())))


def main(mode):
    score = take('spare_bounds.holo',SCORE)
    historical = take('stop_partition.holo',PREVIOUS)
    edit = take('short_fit.holo',FIT)['event']['code']
    rows = [x for x in historical['outputs'] if x['n']>=16]+[score['partition']]
    totals = []
    branches = {}
    for base,expected in zip(rows,score['reference']+[score['test']],strict=True):
        n = base['n']
        num = Counter()
        for (a,b,d),m in base['intervals']:
            if not b:
                continue
            t = expected['price']-d-1
            check(a==2 and 0<=t<=2,'Not a two-name prefix')
            if b==1 or b<=t:
                for pattern in product((0,1),repeat=b):
                    if any(pattern):
                        num[sum(pattern)+2] += m
            else:
                if (b,t) not in branches:
                    branches[b,t] = audit(b,t,edit)
                for answer in branches[b,t]['closed']:
                    num[len(answer)+2] += m
        check(expected['counts']['learned'][2:]==[num[i] for i in range(3,n+1)],
              'Actual branch execution differs')
        totals.append([n,num[3],num[4]])
    print(totals,len(branches),flush=True)
    seal('last_branches.holo',mode,dict(score=SCORE,results=totals,records=list(branches.values()),
                                       code=source('spare_audit.py','short_budget.py')))


if __name__=='__main__':
    main(argv[1])

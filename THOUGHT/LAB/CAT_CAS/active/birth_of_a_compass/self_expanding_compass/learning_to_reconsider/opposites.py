"""A concrete case of equal confidence with opposite optimal questions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B opposites.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test the sufficiency of current confidence for control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed frames with two possible follow-ups
"""
from collections import Counter
from sys import argv
from archive import check,emit,source
from transfer_banks import signed

FIRST = ((2,-1,3,4),(1,2,4,3))
NEXT = ((1,-2,3,4),(4,3,2,1))


def run(mode):
    lib = signed()
    group = lib.group(4)
    inverse = [lib.inverse(f) for f in group]
    reports = {p:lib.replies(p,group,inverse) for p in FIRST+NEXT}
    results = []
    for i,first in enumerate(FIRST):
        row = []
        for j,plan in enumerate(((first,),(first,NEXT[0]),(first,NEXT[1]))):
            buckets = {}
            for k,f in enumerate(group):
                reply = tuple(reports[p][k] for p in plan)
                totals = buckets.setdefault(reply,[0,0])
                totals[int(f[0]*f[1]>0)] += 1
            hist = sorted(Counter(map(tuple,buckets.values())).items())
            check(len(buckets)==(12,24,96)[j] and sum(x+y for x,y in buckets.values())==384,
                  'Wrong reply counts')
            decisive = (j==i+1)
            check(all((x*y==0 if decisive else x==y) for x,y in buckets.values()),'Wrong confidence')
            row.append(hist)
        results.append(row)
        print(first,row)
    emit('opposites.holo',mode,dict(first=FIRST,menu=NEXT,votes=results,
                                    source=source('opposites.py','transfer_banks.py')))


if __name__=='__main__':
    run(argv[1])

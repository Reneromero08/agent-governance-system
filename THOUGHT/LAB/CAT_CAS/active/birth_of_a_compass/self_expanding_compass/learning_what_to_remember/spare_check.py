"""Count the remaining cost on each inherited branch and audit the new devices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from collections import Counter
from math import comb
from sys import argv
from evidence import source,check,seal,take
from short_budget import instruction,final_group,examples,controller
from reconsider_stop import simulate
from stop_partition import count

FIT = '0d10948a14cdfb2fc32a8454534c6cdf72c23809490d70d39ae8b15d961f9c8d'
FIRST = '5f135ab6901d7850ba7a1e26c9e143baeca37838e799d4b2ae1167378d5b3d6d'
SECOND = '1863dd92826f46cea507824dd550f475bd00f862705c4979a1b813e8d6dd3b1c'
PREVIOUS = 'f81496f1772deeaae80d78b03f43752d091f073358cf93ff736f8bd3bbadc6a5'


def validate(model,stop,edit):
    check(edit==[5,0,5],'Unrecognized program')
    for b in range(2,513):
        for step in (0,1):
            q = set(instruction(b,step,edit[2*step]))
            check(set(range(b))-q=={(b//2+step)%b},'Incorrect omitted index')
        if b<=10:
            for t in range(1,min(b,3)):
                for group in examples(b):
                    result = final_group(list(range(b)),t,edit,
                                         lambda s:int(bool(s.intersection(group))))
                    omitted = {(b//2+i)%b for i in range(t)}
                    expected = list(group) if len(group)==1 and set(group)<=omitted else None
                    check(result==expected,'Wrong decision')
    for n in range(3,11):
        for t in (2*(n-1).bit_length()+1,2*n):
            for xs in examples(n):
                prev = controller(n,t,model,stop,edit,simulate(model[2:5],xs),'parent')
                now = controller(n,t,model,stop,edit,simulate(model[2:5],xs),'learned')
                check((now is None or now==list(xs)) and (prev is None or now==prev),
                      'Lost an old decision')


def coverage(table):
    n = table['n']
    cap = 2*(n-1).bit_length()+1
    totals = {k:Counter() for k in ('parent','single','learned','hand')}
    remainder = Counter()
    for (a,b,d),m in table['intervals']:
        check(d+int(b>0)<=cap and (not b or a==2),'Unfamiliar leaf')
        for result in totals.values():
            result[a] += m
        if not b:
            continue
        t = cap-d-1
        check(t in (0,1,2),'Wider residual policy requires separate proof')
        remainder[t] += m
        if b==1 or b<=t:
            for result in totals.values():
                for j in range(1,b+1):
                    result[a+j] += m*comb(b,j)
        else:
            # At least one name remains and it is not possible to scan all.
            # Singles can force an answer only if all but one are ruled out.
            # Each distinct omission can settle exactly its singleton.
            totals['single'][a+1] += m*int(t==b-1)
            for name in ('learned','hand'):
                totals[name][a+1] += m*t
    rows = {arm:[values[i] for i in range(1,n+1)] for arm,values in totals.items()}
    check(rows['parent']==table['covered']['original'] and
          rows['learned'][:2]==[n,comb(n,2)] and all(a<=b for a,b in zip(
          rows['parent'],rows['learned'],strict=True)),'Wrong baseline')
    print(n,cap,[(arm,row[2],sum(row)) for arm,row in rows.items()],flush=True)
    return dict(n=n,counts=rows,price=cap,spare=sorted(remainder.items()))


def main(mode):
    model,stop,edit = [take(f,p)['event']['code'] for f,p in (
        ('regroup.holo',FIRST),('omission.holo',SECOND),('short_fit.holo',FIT))]
    validate(model,stop,edit)
    historical = [coverage(t) for t in take('stop_partition.holo',PREVIOUS)['outputs']
                  if t['n']>=16]
    new = count(512,model,stop)
    result = coverage(new)
    seal('spare_bounds.holo',mode,dict(model=[FIRST,SECOND,FIT],parent=PREVIOUS,
         reference=historical,test=result,partition=new,
         source=source('spare_check.py','stop_partition.py','short_budget.py','SPARE_PLAN.md')))


if __name__=='__main__':
    main(argv[1])

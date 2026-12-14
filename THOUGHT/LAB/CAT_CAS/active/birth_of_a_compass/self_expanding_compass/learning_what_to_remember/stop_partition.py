"""Post-score exhaustive count via disjoint intervals of nonempty switch sets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from collections import Counter
from math import comb
from sys import argv
from evidence import check,ident,source,take,seal
from bundle_search import cases,class_of,ask_next
from reconsider_stop import question,search,simulate
from stop_panels import caps

MODEL = '5f135ab6901d7850ba7a1e26c9e143baeca37838e799d4b2ae1167378d5b3d6d'
EDIT = '1863dd92826f46cea507824dd550f475bd00f862705c4979a1b813e8d6dd3b1c'


def count(n,program,edit):
    check(program==[5,8,0,1,1,0] and edit==[17,0,2],'Unsupported program')
    volumes = Counter()
    leaves = []
    def visit(pending,path,upper,positive):
        if len(pending)>1:
            test = ask_next(pending,program[2:5],program[-1])
            check(0<len(test)<n and all(x!=test for x,_ in path),'Repeated question')
            for z in (0,1):
                rest = [h for h in pending if program[2+class_of(test,h)]==z]
                check(0<len(rest)<len(pending),'Unaccounted reply')
                visit(rest,path+[(test,z)],upper if z else upper-test,
                      positive+[test] if z else positive)
            return
        chosen = set(pending[0])
        forced = set()
        for clause in positive:
            options = clause&upper
            check(options and clause&chosen,'Unrealizable branch')
            if len(options)==1:
                forced.update(options)
        check(chosen==forced and chosen<=upper,'No exact interval')
        # All positives hold on the lower endpoint. The upper endpoint
        # avoids all negatives. Thus any subset of the difference is free.
        extra = upper-chosen
        plan = dict(choices=sorted(chosen),trace=path)
        check(extra==question(n,plan,edit[0]),'Different confirmation')
        check(not extra or all(xs!=extra and not (len(xs)==1 and xs<=extra)
              for xs,z in path),'Incorrect price for an unasked name')
        d = len(path)
        check(d<2*n,'Parent timeout')
        volumes[len(chosen),len(extra),d] += 1
        leaves.append([sorted(chosen),sorted(extra),d])
    visit(cases(n),[],set(range(n)),[set(range(n))])
    check(len(leaves)==n*(n+1)//2,'Missing leaves')
    # The first test on the optional group rejects all extras in one
    # answer when it returns zero. Otherwise the reader tests them all.
    # With only one optional name it reuses that answer from the cache.
    bill = Counter()
    for (a,b,d),mult in volumes.items():
        charge = d+int(b!=0)
        bill[a,charge] += mult
        for k in range(1,b+1):
            bill[a+k,charge+(b if b>1 else 0)] += mult*comb(b,k)
    totals = Counter()
    paid = {name:Counter() for name in caps(n)}
    for (k,price),quantity in bill.items():
        totals[k] += quantity
        for label,limit in caps(n).items():
            if price<=limit:
                paid[label][k] += quantity
    check(all(totals[k]==comb(n,k) for k in range(1,n+1)) and
          sum(totals.values())==(1<<n)-1,'Lost mass')
    if n<=10:
        literal = Counter()
        for bits in range(1,1<<n):
            live = [i for i in range(n) if bits>>i&1]
            run = search(n,2*n,program,edit,simulate(program[2:5],live))
            check(run['answer']==live,'Bad direct run')
            literal[len(live),len(run['trace'])] += 1
        check(bill==literal,'Different price')
    peak = max(d for k,d in bill)
    print(n,len(leaves),peak,[sum(c.values()) for c in paid.values()],
          [paid['original'][j] for j in (1,2,3)],flush=True)
    return dict(n=n,leaves=len(leaves),partition=ident(leaves),cost=ident(sorted(bill.items())),
                intervals=sorted(volumes.items()),members=sum(totals.values()),peak=peak,
                covered={key:[counts[j] for j in range(1,n+1)] for key,counts in paid.items()})


def main(mode):
    proposal = take('omission.holo',EDIT)['event']['code']
    prior = take('regroup.holo',MODEL)['event']['code']
    outputs = [count(n,prior,proposal) for n in (3,4,5,6,7,8,9,10,16,32,64,128,256)]
    seal('stop_partition.holo',mode,dict(outputs=outputs,program=MODEL,edit=EDIT,
            source=source('stop_partition.py','bundle_search.py','reconsider_stop.py','stop_panels.py')))


if __name__=='__main__':
    main(argv[1])

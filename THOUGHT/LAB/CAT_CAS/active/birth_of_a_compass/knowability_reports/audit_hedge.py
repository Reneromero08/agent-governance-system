"""Frozen game census, compression witnesses and single-use deployment ledger.

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B audit_hedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,open_record,envelope,transition
from audit_graft import seal
from hedge import raw_fit,compiler,schedule
from hedge_check import reduced,check_panel,weight_closure,hard,hand,execute,add,Paid,deletion

KIND = 'compass.hedge.v1'


def census(code):
    hist = Counter()
    pair = None
    first = {}
    examples = {}
    for f in range(1,1<<16):
        d = reduced(4,f,code)[0]
        hist[str(d)] += 1
        examples.setdefault(str(d),f)
        signature = weight_closure(4,f)
        if signature in first and pair is None:
            a,y = first[signature]
            if y!=d:
                pair = [signature,a,y,f,d]
        first.setdefault(signature,(f,d))
    return dict(hist=hist,compression=pair,examples=examples)


def shifted(n):
    # Deliberately violate constancy of the effect. All observed receipts
    # of the all-low, positive-effect path are still reproduced.
    signs = [-1]*(n-1)+[1]
    return dict(n=n,control_count=n-1,test_bill=3,true_total_effect=sum(signs),
                apparent=1)


def erased(n):
    # After erasing the labels these two pairs are both legal grammar
    # programs but make different proposals on the same interior hole.
    leaf = lambda i:(2,3,i)
    one = (2,leaf(3),leaf(4))
    two = (2,leaf(4),leaf(4))
    a = next(schedule(n,1,(two,one)))
    b = next(schedule(n,1,(two,two)))
    assert a!=b
    return [a,b]


def scale(program,rng):
    stats = {arm:Counter() for arm in ('live','direct','random')}
    times = Counter()
    stream = sha256()
    rows = []
    for n in (9,10,17,65,257,1025):
        for hole in (range(1,n) if n<=10 else (1,n//2,n-1)):
            if n<=10:
                words = [x for x in range(1<<n) if x.bit_count()!=hole]
            else:
                words = [0,(1<<n)-1]
                for _ in range(12):
                    x = rng.getrandbits(n)
                    words.append(x^1 if x.bit_count()==hole else x)
            worst = hard(n,hole)
            tasks = [(x,s) for x in words for s in (-1,1)]+[worst]
            peak = 0
            for x,s in tasks:
                assert x.bit_count()!=hole
                t = process_time()
                a = execute(n,hole,x,s,schedule(n,hole,program))
                times['live'] += process_time()-t
                t = process_time()
                b = execute(n,hole,x,s,hand(n,hole))
                times['direct'] += process_time()-t
                assert a.receipt.digest()==b.receipt.digest() and a.rounds==b.rounds
                add(stats['live'],a,s)
                add(stats['direct'],b,s)
                peak = max(peak,a.rounds)
                t = process_time()
                c = Paid(n,x,s)
                old = rng.getrandbits(n)
                c.batch(old,((1<<n)-1)^old)
                answer = c.finish(lambda z:z.bit_count()!=hole)
                add(stats['random'],c,answer)
                times['random'] += process_time()-t
                stream.update(pack([n,hole,x,s,a.rounds,a.cost,old,answer]))
                stream.update(a.receipt.digest())
                stream.update(c.receipt.digest())
            assert peak==a.rounds==max(hole,n-hole)
            rows.append([n,hole,len(tasks),peak,a.cost])
    print('execution CPU',times)
    return dict(rows=rows,stats=stats,hash=stream.hexdigest(),deleted=deletion(1025),
                miss=shifted(1025))


def main(mode):
    assert __debug__ and mode in ('check','record')
    t0 = process_time()
    times = Counter()
    code,fit = raw_fit()
    times['raw'] = process_time()-t0
    print('raw',code,fit,flush=True)
    t = process_time()
    first = dict(code=code)
    history = [transition({},first,'induce_recursion',0)]
    initial = envelope(KIND,first,history,'choose cheaper policy')
    memory = open_record(initial,digest(initial),KIND)
    times['archive'] += process_time()-t
    t = process_time()
    arithmetic,lessons = compiler(memory['code'])
    times['compile'] = process_time()-t
    print('compiled',arithmetic,lessons['counts'],flush=True)
    t = process_time()
    second = memory|dict(program=arithmetic)
    history.append(transition(memory,second,'generalize_own_trials',1))
    packet = envelope(KIND,second,history,'choose cheaper policy')
    memory = open_record(packet,digest(packet),KIND)
    assert pack(memory)==pack(second)
    times['archive'] += process_time()-t
    t = process_time()
    rng = Random(361222)
    panel = check_panel(memory['code'],rng)
    times['panel'] = process_time()-t
    print('panel',panel['stats'],flush=True)
    t = process_time()
    stress = scale(memory['program'],rng)
    times['scale'] = process_time()-t
    print('large',stress['stats'],stress['rows'][-3:],flush=True)
    t = process_time()
    four = census(memory['code'])
    times['four'] = process_time()-t
    print('census',four,flush=True)
    evidence = dict(plan=digest((ROOT/'HEDGE_TEST.md').read_bytes()),school=fit,erased=erased(1025),
                    first=digest(initial),initial_bytes=len(initial),lessons=lessons,
                    panel=panel,scale=stress,census=four)
    seal('hedge.holo',packet,mode=='record')
    seal('hedge_stream.json',pack(evidence)+b'\n',mode=='record')
    print('cpu',times,process_time()-t0,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])

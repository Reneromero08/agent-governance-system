"""Transfer to four laws and run wider complete-support problems without a dense bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from itertools import product,combinations
from random import Random
from sys import argv
from evidence import check,ident,source,seal
from inverse_cold import current,NET
from inverse_language import opening,recover_family
from packed_inverse import generate
from build_query import Bank
from generation_controls import ARMS,acquire,forecast,assess,follow,remaining,totals
from law_devices import load,PIN,bit,device
from mixed_laws import model,act

SMALL = ARMS+['parent','no_capacity','fixed']
WIDE = ['learned','ablate','finished','random']


def audit_wide(owner,n,prefix):
    # Independent closed forms for the two raw words. Construct all
    # allowed error patterns in the one word that directly fixes s.
    full = (1<<n)-1
    single = dict(prefix)
    a = sum(single[1<<i]<<i for i in range(n))
    b = sum(single[full^(1<<i)]<<i for i in range(n))
    extra = [(q,z) for q,z in prefix if q.bit_count() not in (1,n-1)]
    out = []
    for t in range(3):
        for bad in combinations(range(n),t):
            error = sum(1<<i for i in bad)
            for d in range(4):
                s = (a if d else b^full)^error
                if not s:
                    continue
                w = s.bit_count()
                other = (s if w==1 else 0,
                         full^s if w==1 else full,
                         full^s if w%2 else s,
                         full^s if w==1 else s if w==2 else 0)[d]
                slack = 2-t-((b if d else a)^other).bit_count()
                if slack>=0:
                    out.append((s,d,slack))
    return sorted(remaining(owner,out,extra))


def fixtures(owner,reader,n,wide):
    sizes = (1,2,3,n-1) if wide else (1,2,2,3,3,4,n-1,n)
    for i,(d,f,size) in enumerate(product(range(4),range(3),sizes)):
        seed = 96330000+n*1000+i
        rng = Random(seed)
        s = sum(1<<x for x in rng.sample(range(n),size))
        for blocks in ((2,3) if wide else (3,)):
            qs = owner.build_fixed_queries(n,blocks*n,seed)
            check(set(opening(n,reader[28]))<=set(qs),'Missing probes')
            flips = sorted(Random(seed+354431).sample(range(len(qs)+(4 if f==2 else 0)),f))
            yield seed,d,s,qs,flips,blocks


def panel(owner,reader,n,wide):
    dense = None if wide else model(reader,n)
    arms = WIDE if wide else SMALL
    rows = []
    for seed,d,s,qs,flips,blocks in fixtures(owner,reader,n,wide):
        prefix = None
        evidence,scores = {},{}
        for arm in arms:
            ask,finish = device(owner,n,s,d,flips,seed,len(qs)+4)
            paid = [(q,ask(q)) for q in qs]
            if prefix is None:
                prefix = paid
                seen,work = generate(reader,n,paid)
                check(work['generated']==4*(1+n+n*(n-1)//2) and seen,'Invalid candidate count')
                bank = Bank(reader,n,seen)
            check(prefix==paid,'Different opening')
            tail = []
            def send(q):
                tail.append((q,ask(q)))
                return tail[-1][1]
            cost = [0]*7
            if arm in ARMS:
                answer,cost,final = acquire(bank,reader[27],set(qs),4,send,arm)
            else:
                policy = 'learned' if arm=='parent' else arm
                answer,_,state,_,_,expense = act(reader[:27],dense,paid,4,send,policy)
                final = sorted((a,b,3-j) for a,b,_,j in dense.worlds(state))
            bill = finish()
            check(bill['issued']==len(paid)+len(tail) and len(tail)<=4
                  and bill['pre']==bill['post'] and all(z==bit(owner,d,s,q)^int(i in flips)
                  for i,(q,z) in enumerate(paid+tail)),'Meter or observation failure')
            labels = {a for a,b,r in final}
            check(final==remaining(owner,seen,tail) and s in labels and
                  answer==(s if len(labels)==1 else 0),'False answer or lost world')
            guaranteed = None
            if not wide and arm in ARMS:
                (*values,tree),effort = forecast(bank,reader[27],set(qs),4,arm)
                follow(tree,tail,answer)
                check(tuple(values)==assess(owner,seen,n,tree,set(qs),4),'Invalid branch')
                guaranteed = values[0]*int(bool(bank.small))
            scores[arm] = [int(answer==s),len(tail),int(bool(answer) and d>=2),
                           guaranteed or 0,*cost]
            evidence[arm] = [answer,tail,ident(bill),ident(final),guaranteed,
                             expense if arm not in ARMS else None]
        expected = audit_wide(owner,n,prefix)
        if not wide:
            literal = remaining(owner,[(a,b,2) for a in range(1,1<<n) for b in range(4)],prefix)
            direct,slow = recover_family(reader,n,prefix)
            check(direct==literal==expected and slow['centers']==work['centers'],'Small audit')
        check(seen==expected and any(a==s and b==d for a,b,t in seen),'Family mismatch')
        rows.append(dict(n=n,blocks=blocks,seed=seed,d=d,size=s.bit_count(),flips=flips,
                         prefix=prefix,family=seen,effort=work,scores=scores,receipts=evidence))
    return rows


def main(mode):
    _,reader = current()
    owner = load()
    common = source('INVERSE_TRIAL.md','inverse_trial.py','inverse_language.py','packed_inverse.py',
                    'inverse_cold.py','generation_controls.py','build_query.py','law_devices.py',
                    'meter.py','mixed_laws.py','horizon_audit.py','fit_generation.py')
    for wide,arms,name in [(False,SMALL,'score28'),(True,WIDE,'wide28')]:
        records = []
        for n in ((16,32,64,128) if wide else (7,8,9,10)):
            rows = panel(owner,reader,n,wide)
            check(len(rows)==96,'Missing trial')
            records.extend(rows)
            print(n,{k:v[:4] for k,v in totals(rows,arms).items()},flush=True)
        print(name,totals(records,arms),flush=True)
        seal(name+'.holo',mode,dict(reader=NET,owner=PIN,arms=arms,records=records,
             total=totals(records,arms),inputs=common))


if __name__=='__main__':
    main(argv[1])

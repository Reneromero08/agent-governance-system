"""Meter code space, disturbances and actual queries for matched preview reuse.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,source,digest,seal,take,ident
from loan_cold import NET,current
from reuse_preview import choose,Replay,Interrupted
from paid_loan import pack_bits,Loan
from combine_queries import external,Strategy,WAVE
from union_trial import raw_cases,add
from generation_controls import remaining
from build_query import Bank
from packed_inverse import generate
from inverse_trial import audit_wide
from law_devices import load,device,bit,PIN
from horizon_devices import device as raw
from bundle_machine import wiring
from future_questions import Model
from policy_trial import Trial

ARCHIVE = '44cf71aca84ec574f928d375f7654880c7878022bc2d5aece58c7a35d7ac807c'
MODES = ('none','clean','anchor','joint')


def stress(reader,wave,m,qs,tape,first):
    # Frozen reference bytes are held by the test only. Keep the
    # answer order, live family and model fixed throughout the loan.
    start = bytes(tape)
    hashes = []
    for event in ('write','read'):
        try:
            choose(reader,wave,m,qs,tape,4,'joint',event)
        except Interrupted:
            check(bytes(tape)==start,'Interrupted data loss')
        else:
            raise ValueError('Missing interruption')
    # Verify causal use with an alternate legal word in the same slot.
    # No altered question reaches a device.
    spare = next(q for q in range(1,m.full) if q not in qs and q!=first)
    loan = Loan(reader,m,qs,tape,'joint')
    try:
        loan.start()
        for q in (first,spare):
            loan.save(q)
            check(loan.load()==q,'Read ignored write')
            hashes.append(digest(tape))
        check(hashes[0]!=hashes[1],'Tape did not change')
    finally:
        loan.restore()
    check(bytes(tape)==start,'Failed to restore alternate')
    return [digest(start),*hashes,digest(tape)]


def sample(reader,wave,owner,n,four,opening,test,old=None):
    reference = None
    costs = {}
    forced = None
    for mode in MODES:
        prefix,read,done = opening()
        if reference is None:
            original = prefix
            if four:
                seen = generate(reader,n,prefix)[0]
                check(seen==audit_wide(owner,n,prefix),'Decoder mismatch')
            else:
                seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],prefix)
            m = Bank(reader,n,seen)
        check(prefix==original,'Changed opening')
        qs = tuple(q for q,z in prefix)
        tape = pack_bits([z for q,z in prefix])
        start = digest(tape)
        pick,bills,first,codec = choose(reader,wave,m,qs,tape,4,mode)
        check(digest(tape)==start and tape==pack_bits([z for q,z in prefix]),
              'Damaged paid record')
        if mode=='joint' and first and test:
            forced = stress(reader,wave,m,qs,tape,first)
        tail = []
        def ask(q):
            z = read(q)
            tail.append((q,z))
            return z
        if mode=='none':
            driver = Strategy(reader,wave,m,pick,4)
            claim,final = driver.act(set(qs),4,ask)
        else:
            driver = Replay(reader,wave,m,pick,4)
            claim,final = driver.play(set(qs),4,ask,first)
        truth,stamp,cells = done(tail)
        labels = {s for s,d,r in final}
        check(truth in labels and claim==(truth if len(labels)==1 else 0)
              and final==remaining(owner,seen,tail) and len(tail)<=4,'Unsafe result')
        actual = driver.work()
        check(actual[0]+bool(first)==len(tail) and (not first or first==tail[0][0]),
              'Query was not replaced')
        public = [pick,bills,tail,claim,stamp,ident(final),cells,start]
        if reference is None:
            reference = public
            if old is not None:
                check(ident(old['paid'])==ident([tail,claim,stamp,ident(final),actual,cells])
                      and old['selected']==pick and ident(bills)==ident(old['bills'])
                      and old['seen']==[list(x) for x in seen],'Archive mismatch')
        check(reference==public,'Intervention changed behavior')
        costs[mode] = [int(bool(first)),*actual,*codec]
    check(costs['none'][0]<=costs['anchor'][0]<=costs['joint'][0]<=costs['clean'][0],
          'Invalid inclusion')
    return dict(n=n,prefix=original,seen=seen,observation=reference,forced=forced,costs=costs)


def banks(factory,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 104150000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = factory.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+9),2)))[t]
        yield bank,seed,d,t,flips


def two(reader,owner,wave,factory,old):
    wire = wiring(reader[:14])
    past = {p['seed']:p for p in take('raw31.holo',ARCHIVE)['records']} if old else {}
    forced = 0
    for n in range(8,13 if old else 11):
        if not old:
            base = Trial(reader,Model(reader,n,n+5),'learned')
        for bank,seed,d,t,flips in (raw_cases if old else banks)(factory,n):
            prior = past.get(seed)
            check(old==(prior is not None),'Unknown seed')
            def opening():
                read,bill = raw(reader,wire,bank,seed,d,flips)
                if old:
                    prefix = prior['prefix']
                    check(all(read(q)==z for q,z in prefix),'Changed raw opening')
                else:
                    _,prefix,_ = base.play(read)
                def done(tail):
                    truth,log,stamp,cells = bill()
                    check(list(log)==[tuple(x) for x in prefix]+tail,'Missing readings')
                    return truth,stamp,cells
                return prefix,read,done
            row = sample(reader,wave,owner,n,False,opening,forced<32,prior)
            forced += int(bool(row['forced']))
            yield dict(row,seed=seed,pattern=t,flips=flips)
        print('replay' if old else 'fresh',n,flush=True)

def four_laws(reader,owner,wave):
    forced = 0
    for n in (8,12,32,128):
        for i,(d,f,size) in enumerate(product(range(4),range(3),(1,2,3,n-1))):
            seed = 104260000+n*1000+i
            rng = Random(seed)
            s = sum(1<<x for x in rng.sample(range(n),size))
            qs = owner.build_fixed_queries(n,2*n,seed)
            flips = sorted(rng.sample(range(len(qs)+(4 if f==2 else 0)),f))
            def opening():
                read,bill = device(owner,n,s,d,flips,seed,len(qs)+4)
                prefix = [(q,read(q)) for q in qs]
                def done(tail):
                    record = bill()
                    check(record['issued']==len(prefix)+len(tail) and record['pre']==record['post']
                          and all(z==bit(owner,d,s,q)^int(j in flips)
                              for j,(q,z) in enumerate(prefix+tail)),'Bad response')
                    return s,ident(record),record['issued']
                return prefix,read,done
            row = sample(reader,wave,owner,n,True,opening,forced<32)
            forced += int(bool(row['forced']))
            yield dict(row,seed=seed,d=d,size=size,flips=flips)
        print('mixed',n,flush=True)


def main(mode):
    _,reader = current()
    factory,wave = external()
    owner = load()
    inputs = source('LOAN_TRIAL.md','loan_trial.py','run_loan.py','reuse_preview.py','paid_loan.py',
                    'loan_cold.py','fit_loan.py','union_trial.py','combine_queries.py',
                    'build_query.py','pair_language.py','policy_trial.py','horizon_devices.py',
                    'generation_controls.py','law_devices.py','packed_inverse.py','inverse_trial.py',
                    'bundle_machine.py','meter.py','future_questions.py','preimage_search.py')
    seeds = set()
    for name,count,stream in [('past32',480,two(reader,owner,wave,factory,True)),
                              ('raw32',288,two(reader,owner,wave,factory,False)),
                              ('score32',192,four_laws(reader,owner,wave))]:
        rows = list(stream)
        ids = {p['seed'] for p in rows}
        check(len(ids)==count==len(rows) and not ids&seeds,'Panel error')
        seeds |= ids
        costs = {a:list(map(sum,zip(*(r['costs'][a] for r in rows),strict=True))) for a in MODES}
        interruptions = sum(bool(r['forced']) for r in rows)
        check(interruptions==min(32,costs['joint'][0]),'Missing interruptions')
        stats = dict(costs=costs,interrupted=2*interruptions,
                     paid=sum(len(r['observation'][2]) for r in rows),
                     solved=sum(bool(r['observation'][3]) for r in rows),
                     preview=add([b[2] for r in rows for b in r['observation'][1]]))
        print(name,stats,flush=True)
        seal(name+'.holo',mode,dict(reader=NET,wave=WAVE,owner=PIN,past=ARCHIVE,
                                    inputs=inputs,total=stats,records=rows))


if __name__=='__main__':
    main(argv[1])

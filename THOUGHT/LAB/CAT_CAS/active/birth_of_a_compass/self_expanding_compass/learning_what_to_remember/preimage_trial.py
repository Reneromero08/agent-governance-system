"""Grade conditional query generation on unseen instruments and a retention panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from sys import argv
from itertools import product
from random import Random
from evidence import check,digest,source,take,seal,ident
from preimage_cold import latest,MODEL
from preimage_search import Driver
from fit_preimage import evaluate
from packed_inverse import generate
from inverse_trial import audit_wide
from build_query import Bank
from generation_controls import acquire,remaining,assess,follow,forecast,totals
from law_devices import load,bit,device,PIN
from bundle_machine import wiring
from horizon_devices import device as raw
from generation_trial import external,panels,FOREIGN
from wave16_replay import WAVE,NEW,play

LIGHT = ['conditional','uniform','simple','beam','random']
FULL = LIGHT+['draws','wave16']


def fixtures(owner,n,wide):
    sizes = (1,2,3,n-1) if wide else (1,2,2,3,3,4,n-1,n)
    for i,(d,f,size) in enumerate(product(range(4),range(3),sizes)):
        seed = 98570000+n*1000+i
        rng = Random(seed)
        s = sum(1<<x for x in rng.sample(range(n),size))
        qs = owner.build_fixed_queries(n,(2 if wide else 3)*n,seed)
        flips = sorted(rng.sample(range(len(qs)+(4 if f==2 else 0)),f))
        yield seed,d,s,qs,flips


def conditioned(reader,m,arm):
    return Driver(reader,m,([6,0,0,0]*3 if arm=='simple' else reader[29]),4,
                  'uniform' if arm=='uniform' else 'normal')


def test(reader,owner,wave,n,open_device,wide,previous=None):
    scores,results = {},{}
    scores_of_roots = {}
    prefix = None
    for arm in (LIGHT if wide else FULL):
        paid,read,done = open_device()
        if prefix is None:
            prefix = paid
            if previous is not None:
                seen = [tuple(x) for x in previous['seen']]
                effort = None
            else:
                seen,effort = generate(reader,n,prefix)
            m = Bank(reader,n,seen)
        check(prefix==paid,'Unequal observations')
        used = set(dict(paid))
        tail = []
        def ask(q):
            z = read(q)
            tail.append((q,z))
            return z
        paths = [0]*4
        if arm in ('conditional','uniform','simple'):
            driver = conditioned(reader,m,arm)
            claim,cost,final = driver.act(used,4,ask)
            paths = driver.counts
        elif arm=='wave16':
            generator = wave.CapacitySynthGenerator(n)
            claim = play(generator,owner,seen,used,ask)
            cost = [0,generator.candidates_evaluated,0,0,generator.decisions,0,0]
            final = remaining(owner,seen,tail)
        else:
            claim,cost,final = acquire(m,reader[27],used,4,ask,'learned' if arm=='beam' else arm)
        truth,stamp = done(tail)
        labels = {s for s,d,t in final}
        check(final==remaining(owner,seen,tail) and truth in labels and len(tail)<=4 and
              claim==(truth if len(labels)==1 else 0),'Wrong paid path')
        guarantee = None
        if not wide and arm!='wave16':
            if arm in ('conditional','simple','uniform'):
                ok,correct,budget,tree = evaluate(conditioned(reader,m,arm),m.start,used,4)
            else:
                (ok,_,correct,budget,tree),_ = forecast(
                    m,reader[27],used,4,'learned' if arm=='beam' else arm)
            a,b,c,d = assess(owner,seen,n,tree,used,4)
            check((a,c,d)==(ok,correct,budget),'Wrong simulated plan')
            follow(tree,tail,claim)
            guarantee = int(bool(m.small))*a
            scores_of_roots[arm] = [guarantee,b,c,d,ident(tree)]
        scores[arm] = [int(bool(claim)),guarantee or 0,len(tail),cost[0],cost[1],*paths]
        results[arm] = [tail,claim,stamp,ident(final)]
    if previous is None:
        check(audit_wide(owner,n,prefix)==seen,'Family error')
        if not wide:
            check(remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(4)],prefix)==seen,
                  'Incomplete initial family')
    else:
        prior = previous['scores']['learned']
        check(scores['beam'][:3]==[prior[1],prior[0],prior[2]],'Parent failed to replay')
    return dict(n=n,prefix=prefix,seen=seen,effort=effort,scores=scores,plans=scores_of_roots,
                results=results,route=conditioned(reader,m,'conditional').route)


def measure(reader,owner,wave,n,wide):
    rows = []
    for seed,d,s,qs,flips in fixtures(owner,n,wide):
        def open_device():
            read,bill = device(owner,n,s,d,flips,seed,len(qs)+4)
            prefix = [(q,read(q)) for q in qs]
            def done(tail):
                record = bill()
                check(record['issued']==len(prefix)+len(tail) and record['pre']==record['post']
                      and all(z==bit(owner,d,s,q)^int(i in flips)
                          for i,(q,z) in enumerate(prefix+tail)),'Bad reading')
                return s,ident(record)
            return prefix,read,done
        row = test(reader,owner,wave,n,open_device,wide)
        rows.append(dict(row,seed=seed,d=d,size=s.bit_count(),flips=flips))
    return rows


def archived(reader,owner,wave,factory):
    before = {p['seed']:p for p in take('score27.holo',NEW)['rows'] if p['k']==4}
    wire = wiring(reader[:14])
    for n in range(8,13):
        for bank,seed,d,t,flips in panels(factory,n):
            p = before[seed]
            def open_device():
                read,bill = raw(reader,wire,bank,seed,d,flips)
                check(all(read(q)==z for q,z in p['prefix']),'Changed archive')
                def done(tail):
                    s,log,stamp,_ = bill()
                    check(list(log[len(p['prefix']):])==tail,'Changed tail')
                    return s,stamp
                return p['prefix'],read,done
            row = test(reader,owner,wave,n,open_device,False,p)
            yield dict(row,seed=seed)


def main(mode):
    _,reader = latest()
    factory,_ = external()
    owner = load()
    stem = FOREIGN/'compass_invariant_to_generator.py'
    check(digest(stem.read_bytes())==WAVE,'Wave drift')
    import compass_invariant_to_generator as wave
    check(str(stem)==wave.__file__,'Module collision')
    common = source('PREIMAGE_TRIAL.md','preimage_trial.py','preimage_search.py',
                    'preimage_cold.py','pair_language.py','fit_preimage.py','build_query.py',
                    'generation_controls.py','packed_inverse.py','inverse_trial.py','meter.py',
                    'generation_trial.py','law_devices.py','wave16_replay.py','horizon_devices.py')
    def save(name,rows,arms,count):
        check(len(rows)==count==len({p['seed'] for p in rows}),'Missing cases')
        stats = totals(rows,arms)
        print(name,stats,flush=True)
        seal(name+'.holo',mode,dict(reader=MODEL,generator=PIN,wave=WAVE,past=NEW,records=rows,
             inputs=common,arms=arms,total=stats))
    for wide,sizes,name in [(False,(8,9,10,11),'score29'),(True,(16,32,64,128),'wide29')]:
        records = []
        arms = LIGHT if wide else FULL
        for n in sizes:
            sample = measure(reader,owner,wave,n,wide)
            records.extend(sample)
            print(n,{a:v[:3] for a,v in totals(sample,arms).items()},flush=True)
        save(name,records,arms,192 if wide else 384)
    save('past29',list(archived(reader,owner,wave,factory)),FULL,480)


if __name__=='__main__':
    main(argv[1])

"""Measure the policy switch with identical budgets and check every protected path.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from sys import argv
from itertools import product
from random import Random
from evidence import check,digest,source,take,seal,ident
from authority_cold import current,NET,lockstep
from preimage_search import Driver
from fit_preimage import evaluate
from change_generator import Switch
from packed_inverse import generate
from inverse_trial import audit_wide
from build_query import Bank
from generation_controls import acquire,remaining,assess,follow,forecast,totals
from law_devices import load,bit,device,PIN
from bundle_machine import wiring
from horizon_devices import device as raw
from generation_trial import external,panels,FOREIGN
from wave16_replay import WAVE,NEW,play

LIGHT = ['switch','beam','previous','once','uniform','simple']
FULL = LIGHT+['draws','wave16']


def fixtures(owner,n,wide):
    sizes = (1,2,3,n-1) if wide else (1,2,2,3,3,4,n-1,n)
    for i,(d,f,size) in enumerate(product(range(4),range(3),sizes)):
        seed = 99730000+n*1000+i
        rng = Random(seed)
        s = sum(1<<x for x in rng.sample(range(n),size))
        qs = owner.build_fixed_queries(n,(2 if wide else 3)*n,seed)
        flips = sorted(rng.sample(range(len(qs)+(4 if f==2 else 0)),f))
        yield seed,d,s,qs,flips


def rule(reader,arm):
    code = list(reader[30])
    if arm=='once':
        code[5] = 0
    if arm in ('uniform','simple'):
        code[6] = 3 if arm=='uniform' else 4
    return code


def trial(reader,wave,owner,n,wide,open_device,old=None):
    scores,logs = {},{}
    prefix = None
    arms = FULL if not wide and old is None else LIGHT if wide else LIGHT[:3]
    for arm in arms:
        paid,read,done = open_device()
        if prefix is None:
            prefix = paid
            seen = ([tuple(x) for x in old['seen']] if old is not None
                    else generate(reader,n,prefix)[0])
            m = Bank(reader,n,seen)
        check(prefix==paid,'Unequal opening')
        used = set(dict(prefix))
        tail = []
        def ask(q):
            z = read(q)
            tail.append((q,z))
            return z
        counts,trace = [0]*4,[]
        if arm in ('switch','once','uniform','simple'):
            driver = Switch(reader,m,rule(reader,arm),4)
            claim,cost,final = driver.act(used,4,ask)
            counts,trace = driver.counts,driver.trace
        elif arm=='previous':
            driver = Driver(reader,m,reader[29],4)
            claim,cost,final = driver.act(used,4,ask)
            counts = driver.counts
        elif arm=='wave16':
            g = wave.CapacitySynthGenerator(n)
            claim = play(g,owner,seen,used,ask)
            cost = [0,g.candidates_evaluated,0,0,g.decisions,0,0]
            final = remaining(owner,seen,tail)
        else:
            claim,cost,final = acquire(m,reader[27],used,4,ask,'learned' if arm=='beam' else arm)
        truth,stamp = done(tail)
        labels = {s for s,d,t in final}
        check(final==remaining(owner,seen,tail) and truth in labels and len(tail)<=4 and
              claim==(truth if len(labels)==1 else 0),'Wrong paid path')
        check(arm not in LIGHT or cost[1]<=6*len(tail),'Budget overrun')
        if arm=='switch':
            path = seen
            for move,action in zip(tail,trace,strict=True):
                simple = 0 if any(s.bit_count()<=2 for s,d,t in path) else 2
                check(action==simple,'Arithmetic changed selected policy')
                path = remaining(owner,path,[move])
        scores[arm] = [int(bool(claim)),len(tail),cost[0],cost[1],*counts]
        logs[arm] = [tail,claim,stamp,ident(final),trace]
    if truth.bit_count()<=2:
        check(logs['switch'][:4]==logs['beam'][:4],'Different real small-target trace')
    if old is None:
        check(audit_wide(owner,n,prefix)==seen,'Wide guard mismatch')
        if not wide:
            check(remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(4)],
                            prefix)==seen,'Small family mismatch')
    plans = {}
    protected = 0
    if not wide:
        ref,_ = forecast(m,reader[27],used,4,'learned')
        for name in ('beam','switch','previous'):
            if name=='beam':
                ok,_,mass,neg,tree = ref
            else:
                driver = (Switch(reader,m,reader[30],4) if name=='switch'
                          else Driver(reader,m,reader[29],4))
                ok,mass,neg,tree = evaluate(driver,m.start,used,4)
            a,b,c,d = assess(owner,seen,n,tree,used,4)
            check((ok,mass,neg)==(a,c,d),'Unfaithful forecast')
            follow(tree,*logs[name][:2])
            if name=='switch':
                protected = lockstep(owner,seen,ref[-1],tree)
                check(ok==ref[0],'Guarantee changed')
            plans[name] = [int(bool(m.small))*ok,b,c,d,ident(tree)]
    if old is not None:
        prior = old['scores']['learned']
        check(plans['beam'][0]==prior[0] and scores['beam'][:2]==prior[1:3],'Retention drift')
    return dict(n=n,prefix=prefix,seen=seen,scores=scores,plans=plans,logs=logs,protected=protected)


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
        row = trial(reader,wave,owner,n,wide,open_device)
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
            row = trial(reader,wave,owner,n,False,open_device,p)
            yield dict(row,seed=seed)


def main(mode):
    _,reader = current()
    factory,_ = external()
    owner = load()
    stem = FOREIGN/'compass_invariant_to_generator.py'
    check(digest(stem.read_bytes())==WAVE,'Wave drift')
    import compass_invariant_to_generator as wave
    check(str(stem)==wave.__file__,'Module collision')
    common = source('AUTHORITY_TRIAL.md','authority_trial.py','change_generator.py',
                    'authority_cold.py','preimage_search.py','pair_language.py',
                    'fit_preimage.py','build_query.py','generation_controls.py','packed_inverse.py',
                    'inverse_trial.py','meter.py','generation_trial.py','law_devices.py',
                    'wave16_replay.py','horizon_devices.py')
    def save(name,rows,arms,count):
        check(len(rows)==count==len({p['seed'] for p in rows}),'Missing cases')
        stats = totals(rows,arms)
        plans = {a:sum(p['plans'][a][0] for p in rows) for a in rows[0]['plans']}
        print(name,plans,stats,flush=True)
        seal(name+'.holo',mode,dict(reader=NET,generator=PIN,wave=WAVE,past=NEW,records=rows,
             inputs=common,arms=arms,total=stats,plans=plans))
    for wide,sizes,name in [(False,(8,9,10,11),'score30'),(True,(16,32,64,128),'wide30')]:
        records = []
        arms = LIGHT if wide else FULL
        for n in sizes:
            sample = measure(reader,owner,wave,n,wide)
            records.extend(sample)
            print(n,{a:v[:2] for a,v in totals(sample,arms).items()},flush=True)
        save(name,records,arms,192 if wide else 384)
    save('past30',list(archived(reader,owner,wave,factory)),LIGHT[:3],480)


if __name__=='__main__':
    main(argv[1])
